"""Order manager node (runs on the Pi): applies voice commands to the delivery order.

Inputs:   /voice/command (delivery_interfaces/VoiceCommand)   from voice_command
          /mission/house_done (delivery_interfaces/DeliveryStop) navigation: house delivered
          /mission/house_failed (std_msgs/String, JSON)  navigation gave up on a house:
              {"color", "number", "reason": no_such_house | unreachable}
          /mission/state (std_msgs/String, latched)   mapping | idle | driving | delivering |
              going_home | stopped
          /slam/map_reset (std_msgs/Empty)     map cleared, nav explores again
Outputs:  /delivery_order (delivery_interfaces/DeliveryOrder, latched)  confirmed order;
              an empty `stops` list means no order; republished after every house report
          /mission/control (std_msgs/String)   stop | resume | return_home
          /mission/context (std_msgs/String, latched)  current situation, for the LLM
          /speech/say (std_msgs/String)        sentences for text-to-speech
"""

import json

from delivery_interfaces.msg import DeliveryOrder, DeliveryStop, VoiceCommand
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Empty, String

from voice_command.command_parser import Command
from voice_command.order_manager_core import OrderManager
from voice_command.order_parser import Stop

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class OrderManagerNode(Node):

    def __init__(self):
        super().__init__('order_manager')
        self.manager = OrderManager(
            confirm_timeout_s=self.declare_parameter('confirm_timeout_s', 20.0).value,
            max_stops=self.declare_parameter('max_stops', 6).value)
        self.order_pub = self.create_publisher(DeliveryOrder, '/delivery_order', LATCHED)
        self.context_pub = self.create_publisher(String, '/mission/context', LATCHED)
        self.control_pub = self.create_publisher(String, '/mission/control', 10)
        self.say_pub = self.create_publisher(String, '/speech/say', 10)
        self.create_subscription(VoiceCommand, '/voice/command', self.on_command, 10)
        self.create_subscription(DeliveryStop, '/mission/house_done', self.on_house_done, 10)
        self.create_subscription(String, '/mission/house_failed', self.on_house_failed, 10)
        self.create_subscription(String, '/mission/state', self.on_nav_state, LATCHED)
        self.create_subscription(Empty, '/slam/map_reset', self.on_map_reset, 1)
        self.create_timer(1.0, lambda: self.run(self.manager.tick()))
        self.last_context = None
        self.publish_context()

    def on_command(self, msg):
        cmd = Command(msg.intent, [Stop(s.color, s.number) for s in msg.stops], msg.position,
                      source=msg.source)
        self.get_logger().info(f'command {msg.intent} {[s.spoken() for s in cmd.stops]} '
                               f'from "{msg.transcript}"')
        self.run(self.manager.handle(cmd))

    def on_house_done(self, msg):
        self.get_logger().info(f'house done: {msg.color} {msg.number}')
        self.run(self.manager.house_done(Stop(msg.color, msg.number)))

    def on_house_failed(self, msg):
        try:
            data = json.loads(msg.data)
            stop = Stop(str(data['color']).lower(), int(data.get('number', -1)))
            reason = str(data.get('reason', ''))
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            self.get_logger().error(f'bad /mission/house_failed {msg.data!r}: {e!r}')
            return
        self.get_logger().warn(f'house failed: {stop.spoken()} ({reason})')
        self.run(self.manager.house_failed(stop, reason))

    def on_nav_state(self, msg):
        if msg.data != self.manager.nav_state:
            self.get_logger().info(f'nav state: {msg.data}')
            self.run(self.manager.nav_state_changed(msg.data))

    def on_map_reset(self, _msg):
        self.get_logger().info('map reset')
        self.run(self.manager.map_reset())

    def run(self, actions):
        for kind, value in actions:
            if kind == 'say':
                self.get_logger().info(f'say: {value}')
                self.say_pub.publish(String(data=value))
            elif kind == 'control':
                self.get_logger().info(f'control: {value}')
                self.control_pub.publish(String(data=value))
            elif kind == 'order':
                msg = DeliveryOrder()
                msg.header.stamp = self.get_clock().now().to_msg()
                msg.stops = [DeliveryStop(color=s.color, number=s.number) for s in value]
                self.order_pub.publish(msg)
                self.get_logger().info(f'order: {[s.spoken() for s in value]}')
        self.publish_context()

    def publish_context(self):
        context = self.manager.context()
        if context != self.last_context:
            self.last_context = context
            self.context_pub.publish(String(data=context))


def main(args=None):
    rclpy.init(args=args)
    node = OrderManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
