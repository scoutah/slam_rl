"""One in-place turn per robot at startup, started only once Cartographer has begun mapping."""
from geometry_msgs.msg import TwistStamped
from nav_msgs.msg import OccupancyGrid
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy


class StartupSpin(Node):
    """Turn the robot once (``count`` x ``rate`` Hz at ``angular_z``), then exit.

    Cartographer anchors ``<ns>/map`` at the robot's pose of its first inserted
    scan, and the merged map / explorer assume that frame has the spawn's zero
    yaw. Spinning on a fixed launch timer raced Cartographer's start-up under
    load: a robot already turning when its first scan went in got a map rotated
    by tens of degrees, i.e. diagonal ghost walls through the merged map and an
    episode lost from the start. So the turn waits for the robot's first map.
    Timers run on sim time, so it is one turn at any sim speed.
    """

    def __init__(self) -> None:
        super().__init__('startup_spin')
        self.declare_parameter('map_topic', 'map')
        self.declare_parameter('cmd_vel_topic', 'cmd_vel')
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('angular_z', 0.5)
        self.declare_parameter('rate', 10.0)
        self.declare_parameter('count', 125)
        # Sim seconds to wait for a map before turning anyway (Cartographer
        # broken): better than never mapping the surroundings at all.
        self.declare_parameter('map_timeout', 60.0)
        self._frame_id = self.get_parameter('frame_id').value
        self._angular_z = float(self.get_parameter('angular_z').value)
        self._remaining = int(self.get_parameter('count').value)
        self._period = 1.0 / float(self.get_parameter('rate').value)
        self.done = False
        self._spin_timer = None

        self._pub = self.create_publisher(
            TwistStamped, self.get_parameter('cmd_vel_topic').value, 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self._map_sub = self.create_subscription(
            OccupancyGrid, self.get_parameter('map_topic').value, self._on_map, latched)
        self._timeout = self.create_timer(
            float(self.get_parameter('map_timeout').value), self._on_timeout)

    def _on_map(self, _msg: OccupancyGrid) -> None:
        self._start('first map received')

    def _on_timeout(self) -> None:
        self.get_logger().warning('no map yet – turning anyway')
        self._start('map timeout')

    def _start(self, why: str) -> None:
        if self._spin_timer is not None:
            return
        self.destroy_timer(self._timeout)
        self.destroy_subscription(self._map_sub)
        self.get_logger().info(f'{why}: turning in place')
        self._spin_timer = self.create_timer(self._period, self._tick)

    def _tick(self) -> None:
        if self._remaining <= 0:
            self._pub.publish(self._twist(0.0))
            self.destroy_timer(self._spin_timer)
            self.done = True
            return
        self._pub.publish(self._twist(self._angular_z))
        self._remaining -= 1

    def _twist(self, angular_z: float) -> TwistStamped:
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.twist.angular.z = angular_z
        return msg


def main(args=None) -> None:
    rclpy.init(args=args)
    node = StartupSpin()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
