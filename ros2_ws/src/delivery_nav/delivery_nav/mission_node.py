"""Carry out delivery orders. With driver: arena it also runs the auto-mapping, so it REPLACES
arena_nav's explore_node: never run both (each would command /cmd_vel).

Nothing moves at launch. Flow:
  launch          state mapping, explore "waiting"; orders are ignored
  /arena/explore  (the drive window's "Start auto-mapping") explore. Pressed again while
                  mapping: cancel and explore again; it also clears a stop. Once the map is
                  ready it is ignored (logged): press N to map again.
  explore failed  stays in mapping, explore "failed" + driver why on /arena/status
                  (the window shows STOPPED WITHOUT FINISHING); the next Start retries
  map ready       explore ended 'arrived' (map frozen) or /slam/frozen, and the houses list
                  arrived -> idle, orders are served
  /slam/map_reset (N) cancel, drop the order, back to waiting for Start
  manual keys     the driver reports 'interrupted' -> stopped; Start (while mapping) or
                  /mission/control resume continues
The arena driver moves only with the parameter enabled:=true (default false: every goal
fails at once with "driver not enabled"), and always yields to /drive/manual.

In:  /arena/explore (Empty)                     start or restart mapping
     /delivery_order (DeliveryOrder, latched)   full remaining order; empty = drop all
     /mission/control (String)                  stop | resume | return_home
     /slam/map_reset (Empty)                    map cleared: wait for Start again
     /slam/frozen (Bool, latched)               map frozen
     /semantic_map/houses (String, JSON)        only with houses_source: semantic
     (driver: arena also reads /map, /scan_fixed, /odom, TF, /slam/*, /drive/manual)
Out: /mission/house_done (DeliveryStop)         house delivered
     /mission/house_failed (String, JSON)       {"color", "number", "reason"}; reason is
                                                no_such_house | unreachable
     /mission/state (String, latched)           mapping | idle | driving | delivering |
                                                going_home | stopped (map ready) |
                                                stopped_mapping (stopped, map not ready)
     /arena/status (String JSON, latched, 2 Hz) explore_node's {enabled, poll, why, mode,
                                                view} + mission, explore (waiting | active |
                                                failed | done), explore_error, order
     /cmd_vel (Twist)                           driver: arena only
"""
import json
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from delivery_interfaces.msg import DeliveryOrder, DeliveryStop
from std_msgs.msg import Bool, Empty, String

from delivery_nav.driver import FakeDriver
from delivery_nav.houses import FakeHouses, SemanticHouses
from delivery_nav.mission_core import Mission
from delivery_nav.runner import Runner

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class MissionNode(Node):
    def __init__(self):
        super().__init__('mission')

        def p(name, default):
            return self.declare_parameter(name, default).value
        self.enabled = bool(p('enabled', False))
        stop_distance = p('stop_distance_m', 0.20)
        explore_s, drive_s = p('fake_explore_s', 5.0), p('fake_drive_s', 5.0)
        approach_gap = p('approach_gap_m', 0.05)
        kind = p('driver', 'arena')
        if kind == 'fake':
            driver = FakeDriver(explore_s, drive_s)
        elif kind == 'arena':
            from arena_nav.ros_adapter import make_driver
            driver = make_driver(self, stop_distance, enabled=self.enabled, view_cap=0.0,
                                 approach_gap=approach_gap)
        else:
            raise ValueError(f'unknown driver "{kind}" (fake | arena)')
        source = p('houses_source', 'semantic')
        if source == 'fake':
            houses = FakeHouses(p('fake_houses', ['red', 'green', 'blue', 'purple']))
        elif source == 'semantic':
            houses = SemanticHouses()
        else:
            raise ValueError(f'unknown houses_source "{source}"')
        mission = Mission(lambda c: houses.find(c) is not None, p('dwell_s', 3.0), time.monotonic,
                          p('time_limit_s', 300.0))
        self.get_logger().info(f'driver {kind}, houses {source}, enabled {self.enabled}; '
                               'waiting for /arena/explore')

        self.done_pub = self.create_publisher(DeliveryStop, '/mission/house_done', 10)
        self.failed_pub = self.create_publisher(String, '/mission/house_failed', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', LATCHED)
        self.status_pub = self.create_publisher(String, '/arena/status', LATCHED)
        self.r = Runner(driver, houses, mission, self.emit, self.log)
        self.driver = driver

        sub = self.create_subscription
        sub(Empty, '/arena/explore', lambda _: self.r.on_explore(), 1)
        sub(DeliveryOrder, '/delivery_order', lambda m: self.r.on_order(m.stops), LATCHED)
        sub(String, '/mission/control', lambda m: self.r.on_control(m.data), 10)
        sub(Empty, '/slam/map_reset', lambda _: self.r.on_reset(), 1)
        sub(Bool, '/slam/frozen', lambda m: self.r.on_frozen(m.data), LATCHED)
        if source == 'semantic':
            sub(String, '/semantic_map/houses', lambda m: self.r.on_houses(m.data), LATCHED)
        self.create_timer(0.1, self.r.tick)
        self.create_timer(0.5, self.publish_status)
        self.r.start()
        self.publish_status()

    def log(self, level, text):
        getattr(self.get_logger(), level)(text)

    def emit(self, kind, *args):
        if kind == 'done':
            self.done_pub.publish(args[0])
        elif kind == 'failed':
            s, reason = args
            self.failed_pub.publish(String(data=json.dumps(
                dict(color=s.color, number=s.number, reason=reason))))
        elif kind == 'state':
            self.state_pub.publish(String(data=args[0]))

    def publish_status(self):
        self.status_pub.publish(String(data=json.dumps(self.r.status(self.enabled), default=str)))


def main():
    rclpy.init()
    node = MissionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.driver.cancel()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
