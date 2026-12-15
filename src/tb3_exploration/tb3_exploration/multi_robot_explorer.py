"""Standalone classical explorer: verified Nav2 costs and marginal team utility."""
from collections import deque
import math

from action_msgs.msg import GoalStatus
from nav2_msgs.action import ComputePathToPose
import numpy as np
import rclpy
from tb3_exploration.cost_utility import Bid, greedy_assignment
from tb3_slam.frontier_utils import (
    GOAL_CLEARANCE_M,
    grid_to_world,
    MIN_GOAL_GRID_DIST,
    reachable_goal_cells,
    WALL_MIN,
    world_to_grid,
)
from tb3_slam.information_gain import visible_information
from tb3_slam.multi_robot_explorer import (
    candidates_for_robot,
    Goal,
    MultiRobotExplorerNode,
    RobotState,
)
from tb3_slam.path_cost import path_length


class ClassicExplorer(MultiRobotExplorerNode):
    """Rank feasible pairs, then greedily assign non-redundant frontier goals."""

    def __init__(self) -> None:
        super().__init__('classic_explorer')
        self._sensor_radius = self.declare_parameter('sensor_radius', 3.5).value
        self._alpha = self.declare_parameter('utility_alpha', 1.0).value
        self._beta = self.declare_parameter('utility_beta', 0.2).value
        self._gamma = self.declare_parameter('utility_gamma', 0.3).value
        self._ranking_timeout = self.declare_parameter('ranking_timeout', 8.0).value
        # Sim seconds a failed target stays excluded for that robot.
        self._failure_memory = self.declare_parameter('failure_memory', 60.0).value
        if any(not math.isfinite(v) or v <= 0 for v in (
                self._sensor_radius, self._alpha, self._beta, self._ranking_timeout,
                self._failure_memory)):
            raise ValueError('sensor radius, utility weights, ranking timeout and '
                             'failure memory must be positive')
        if not math.isfinite(self._gamma) or self._gamma < 0:
            raise ValueError('utility_gamma must be finite and non-negative')
        self._round = None
        self._round_generation = 0
        self._pending_plans = {}
        self._planning_candidates = {}
        self._confirmed = []
        self._failed = {ns: [] for ns in self._robots}
        self._assigned_frontiers = {}
        self._last_report = {}

    def _decide(self) -> None:
        if self._coverage_done or self._latest_map is None:
            return
        msg = self._latest_map
        grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        for io in self._robots.values():
            if not io.goal_active or io.current_goal is None:
                continue
            # Only a target that is now mapped as a wall is hopeless. Re-checking
            # footprint-safe FREE reachability here cancelled goals Nav2 was
            # still driving to (doorways read UNCERTAIN until crossed, and the
            # check changes with the robot's own position); a truly unreachable
            # goal ends through Nav2 or the no-progress watchdog instead.
            target = world_to_grid(io.current_goal.x, io.current_goal.y, msg)
            if target is None or grid[target] >= WALL_MIN:
                self._cancel_goal(io, 'target is now occupied on merged map')
        now = self.get_clock().now().nanoseconds * 1e-9
        if self._round is not None:
            if now - self._round_started >= self._ranking_timeout:
                self.get_logger().warning('[rank] timeout; using only confirmed Nav2 paths')
                self._finish_ranking(timed_out=True)
            return

        self._round_map = self._latest_map
        self._round_starts = {}
        queues = {}
        for ns, io in self._robots.items():
            pos = self._robot_pos(io)
            if (io.goal_active or io.recovering or pos is None
                    or not io.path_client.server_is_ready()):
                continue
            found = candidates_for_robot(self._round_map, RobotState(ns, *pos))
            candidates = [c for c in found if not self._was_failed(ns, c.x, c.y, now)]
            if not candidates:
                self._report(ns, f'no candidates: all {len(found)} frontier goals failed recently'
                             if found else 'no candidates: no reachable frontier goal')
            if candidates:
                # Short plans first so a slow planner still yields useful verified pairs.
                candidates.sort(key=lambda c: (math.hypot(c.x - pos[0], c.y - pos[1]), c.cell))
                queues[ns] = deque(candidates)
                self._round_starts[ns] = pos
        if not queues:
            return
        self._round = queues
        self._round_started = now
        self._round_generation += 1
        self._confirmed = []
        self._pending_plans = {ns: None for ns in queues}
        for ns in queues:
            self._plan_next(ns, self._round_generation)

    def _plan_next(self, ns, generation) -> None:
        if generation != self._round_generation or self._round is None:
            return
        if not self._round[ns]:
            self._pending_plans.pop(ns, None)
            self._planning_candidates.pop(ns, None)
            if not self._pending_plans:
                self._finish_ranking()
            return
        candidate = self._round[ns].popleft()
        self._planning_candidates[ns] = candidate
        # Nav2 only knows <ns>/map, so plan in the robot's own frame like _dispatch.
        io = self._robots[ns]
        start = self._goal_in_robot_frame(io, *self._round_starts[ns])
        goal = self._goal_in_robot_frame(io, candidate.x, candidate.y)
        if start is None or goal is None:
            self._plan_next(ns, generation)
            return
        request = ComputePathToPose.Goal()
        request.use_start = True
        request.start = start
        request.goal = goal
        try:
            future = self._robots[ns].path_client.send_goal_async(request)
        except Exception as error:  # noqa: BLE001
            self.get_logger().warning(f'[rank] {ns} planner request failed: {error}')
            self._plan_next(ns, generation)
            return
        future.add_done_callback(
            lambda f: self._plan_response(f, ns, candidate, generation))

    def _plan_response(self, future, ns, candidate, generation) -> None:
        try:
            handle = future.result()
        except Exception:  # noqa: BLE001
            self._plan_next(ns, generation)
            return
        if generation != self._round_generation or self._round is None:
            if handle.accepted:
                handle.cancel_goal_async()
            return
        if not handle.accepted:
            self._plan_next(ns, generation)
            return
        self._pending_plans[ns] = handle
        handle.get_result_async().add_done_callback(
            lambda f: self._plan_result(f, ns, candidate, generation))

    def _plan_result(self, future, ns, candidate, generation) -> None:
        if generation != self._round_generation or self._round is None:
            return
        self._pending_plans[ns] = None
        try:
            response = future.result()
            result = response.result
            length = path_length(result.path)
            if (response.status == GoalStatus.STATUS_SUCCEEDED and result.error_code == 0
                    and len(result.path.poses) >= 2 and length is not None
                    and math.isfinite(length) and length > 0):
                self._confirmed.append((ns, candidate, length))
        except Exception as error:  # noqa: BLE001
            self.get_logger().warning(f'[rank] {ns} planner result failed: {error}')
        self._plan_next(ns, generation)

    def _finish_ranking(self, timed_out=False) -> None:
        self._round_generation += 1
        self._round = None
        if timed_out:
            now = self.get_clock().now().nanoseconds * 1e-9
            for ns, candidate in self._planning_candidates.items():
                self._failed[ns].append((candidate.x, candidate.y, now))
        self._planning_candidates.clear()
        for handle in self._pending_plans.values():
            if handle is not None:
                handle.cancel_goal_async()
        self._pending_plans.clear()
        if self._coverage_done:
            return
        msg = self._latest_map
        grid = np.asarray(msg.data, dtype=np.int8).reshape(msg.info.height, msg.info.width)
        resolution = msg.info.resolution
        information = {}

        def visible(cell):
            if cell not in information:
                information[cell] = visible_information(
                    grid, cell, resolution, self._sensor_radius)
            return information[cell]

        covered, reserved, goal_cells = set(), set(), set()
        for ns, io in self._robots.items():
            if io.goal_active and io.current_goal is not None:
                cell = world_to_grid(io.current_goal.x, io.current_goal.y, msg)
                if cell is not None:
                    covered.update(visible(cell))
                    reserved.add(cell)
                    goal_cells.add(cell)
                for point in self._assigned_frontiers.get(ns, ()):
                    frontier_cell = world_to_grid(*point, msg)
                    if frontier_cell is not None:
                        reserved.add(frontier_cell)

        # Where each teammate will be: its active goal, else its current position.
        anchors = {}
        for ns, io in self._robots.items():
            if io.goal_active and io.current_goal is not None:
                anchors[ns] = (io.current_goal.x, io.current_goal.y)
            else:
                anchors[ns] = self._robot_pos(io)

        reachable, poses, bids, targets = {}, {}, [], {}
        for ns, candidate, length in self._confirmed:
            io = self._robots[ns]
            pos = self._robot_pos(io)
            cell = world_to_grid(candidate.x, candidate.y, msg)
            if io.goal_active or pos is None or cell is None:
                continue
            robot_cell = world_to_grid(*pos, msg)
            if ns not in reachable:
                reachable[ns] = reachable_goal_cells(
                    grid, robot_cell, math.ceil(GOAL_CLEARANCE_M / resolution))
                poses[ns] = pos
            if (not reachable[ns][cell] or robot_cell is None
                    or math.dist(cell, robot_cell) < MIN_GOAL_GRID_DIST):
                continue
            frontier = frozenset(
                mapped for old_cell in candidate.frontier_cells
                if (mapped := world_to_grid(*grid_to_world(old_cell, self._round_map), msg))
                is not None)
            rivals = [math.hypot(candidate.x - a[0], candidate.y - a[1])
                      for other, a in anchors.items() if other != ns and a is not None]
            own = math.hypot(candidate.x - pos[0], candidate.y - pos[1])
            rival_gap = max(0.0, own - min(rivals)) if rivals else 0.0
            bids.append(Bid(ns, cell, length, visible(cell), frontier, rival_gap))
            targets[ns, cell] = candidate

        chosen = greedy_assignment(
            bids, resolution, self._sensor_radius, alpha=self._alpha, beta=self._beta,
            gamma=self._gamma,
            reserved_information=frozenset(covered), reserved_frontiers=frozenset(reserved),
            # Two cells of margin: the dispatcher measures the same rule in
            # world coordinates, which differ from cell centres by rounding.
            reserved_goals=frozenset(goal_cells),
            min_separation=self._min_goal_separation + 2 * resolution)
        assigned = {bid.robot for bid in chosen}
        for ns in self._round_starts:
            if ns not in assigned:
                own = [b for b in bids if b.robot == ns]
                self._report(ns, f'no assignment: {sum(c[0] == ns for c in self._confirmed)} '
                                 f'Nav2-confirmed, {len(own)} usable bids')
        for bid in chosen:
            candidate = targets[bid.robot, bid.cell]
            self._assigned_frontiers[bid.robot] = [grid_to_world(c, msg) for c in bid.frontier]
            self.get_logger().info(
                f'[assign] {bid.robot} target=({candidate.x:.2f},{candidate.y:.2f}) '
                f'path={bid.path_length:.2f}m '
                f'gain={len(bid.information - covered) * resolution**2:.2f}m2')
            covered.update(bid.information)
            self._last_report.pop(bid.robot, None)
            self._dispatch(self._robots[bid.robot], Goal(
                candidate.x, candidate.y, candidate.group_size, bid.path_length), poses[bid.robot])

    def _was_failed(self, ns, x, y, now) -> bool:
        # Failures expire: a frontier that failed while its doorway was still
        # mapped as uncertain is often fine later, and a permanent blacklist
        # left robots without candidates ("exhausted") until their next success.
        self._failed[ns] = [f for f in self._failed[ns] if now - f[2] < self._failure_memory]
        return any(math.hypot(x - gx, y - gy) < 0.4 for gx, gy, _ in self._failed[ns])

    def _remember_failure(self, io) -> None:
        if io.current_goal is not None:
            now = self.get_clock().now().nanoseconds * 1e-9
            self._failed[io.ns].append((io.current_goal.x, io.current_goal.y, now))

    def _report(self, ns, text) -> None:
        """Log a robot's ranking status only when it changes (it repeats every cycle)."""
        if self._last_report.get(ns) != text:
            self._last_report[ns] = text
            self.get_logger().info(f'[rank] {ns}: {text}')

    def _cancel_goal(self, io, reason) -> None:
        # Goals cut short by the episode end (coverage or episode_manager's
        # stuck/timeout file) are not failures of that frontier.
        if not self._coverage_done:
            self._remember_failure(io)
        self._assigned_frontiers.pop(io.ns, None)
        super()._cancel_goal(io, reason)

    def _on_goal_response(self, future, ns, generation) -> None:
        try:
            handle = future.result()
        except Exception:  # noqa: BLE001
            if generation == self._robots[ns].goal_generation:
                self._cancel_goal(self._robots[ns], 'navigation request failed')
            return
        if generation == self._robots[ns].goal_generation and not handle.accepted:
            self._remember_failure(self._robots[ns])
        super()._on_goal_response(future, ns, generation)

    def _on_goal_result(self, future, ns, generation) -> None:
        io = self._robots[ns]
        if generation != io.goal_generation:
            return
        try:
            succeeded = future.result().status == GoalStatus.STATUS_SUCCEEDED
        except Exception:  # noqa: BLE001
            self._cancel_goal(io, 'navigation result failed')
            return
        moved = self._progress_since_dispatch(io)
        if succeeded and moved is not None and moved >= self._min_progress:
            self._failed[ns].clear()
        else:
            self._remember_failure(io)
        self._assigned_frontiers.pop(ns, None)
        super()._on_goal_result(future, ns, generation)

    def _watch_episode_end(self) -> None:
        super()._watch_episode_end()
        # stuck/timeout end: also stop the in-flight planner ranking round.
        if self._coverage_done and self._round is not None:
            self._finish_ranking()

    def _finish(self, coverage) -> None:
        super()._finish(coverage)
        if self._round is not None:
            self._finish_ranking()
        for io in self._robots.values():
            if io.goal_active:
                self._cancel_goal(io, 'episode finished')


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ClassicExplorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
