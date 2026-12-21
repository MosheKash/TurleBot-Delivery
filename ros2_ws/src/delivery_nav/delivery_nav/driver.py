"""How the robot moves. The mission node calls these and polls for the result.

The real driver is arena_nav's Driver (mission_node `driver: arena`, built with
arena_nav.ros_adapter.make_driver); FakeDriver below is for tests and dry runs.

poll() is 'idle' with no goal, else 'active', then 'arrived', 'failed' or 'interrupted'
(manual driving took over: not the house's fault) until the next call. Every method must return quickly. cancel() must stop the robot.
"""
import time


class FakeDriver:
    """Pretends to drive by waiting. Never publishes /cmd_vel."""

    def __init__(self, explore_s, drive_s, clock=time.monotonic):
        self.explore_s, self.drive_s, self.clock = explore_s, drive_s, clock
        self.end = None

    def explore(self):
        self.end = self.clock() + self.explore_s

    def go_to_house(self, house):
        self.end = self.clock() + self.drive_s

    def go_home(self):
        self.end = self.clock() + self.drive_s

    def cancel(self):
        self.end = None

    def poll(self):
        if self.end is None:
            return 'idle'
        return 'arrived' if self.clock() >= self.end else 'active'
