"""The startup turn must not begin before Cartographer has produced the robot's first map."""
from nav_msgs.msg import OccupancyGrid
import pytest
import rclpy

from tb3_slam.startup_spin import StartupSpin


@pytest.fixture
def spin():
    rclpy.init()
    node = StartupSpin()
    node._remaining = 3     # a short turn: 3 commands, then the stop
    sent = []
    node._pub = type('Pub', (), {'publish': lambda self, msg: sent.append(msg)})()
    try:
        yield node, sent
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_no_turn_before_the_first_map(spin):
    node, sent = spin
    assert node._spin_timer is None
    assert not sent


def test_turn_starts_on_first_map_and_ends_with_a_stop(spin):
    node, sent = spin
    node._on_map(OccupancyGrid())
    node._on_map(OccupancyGrid())       # a later map must not restart the turn
    for _ in range(4):
        node._tick()
    assert [m.twist.angular.z for m in sent] == [0.5, 0.5, 0.5, 0.0]
    assert node.done


def test_turns_anyway_after_the_map_timeout(spin):
    node, sent = spin
    node._on_timeout()
    node._tick()
    assert sent and sent[0].twist.angular.z == 0.5
