"""Voice command node: listens for a delivery order, reads it back, waits for "confirm".

States (published on /voice/state):
  WAIT_ORDER  listening for a list of house colors (and numbers)
  CONFIRM     order read back; listening only for confirm / cancel
  IDLE        not listening (order sent, or started idle); /voice/listen re-arms

Inputs:   /audio (audio_common_msgs/AudioDataStamped, S16LE mono)
          /voice/text_input (std_msgs/String)  typed text, skips the recognizer (testing)
          /voice/listen (std_msgs/Empty)       go back to WAIT_ORDER
Outputs:  /delivery_order (delivery_interfaces/DeliveryOrder, transient local) on confirm
          /voice/transcript (std_msgs/String)  every recognized utterance
          /speech/say (std_msgs/String)        sentences for a text-to-speech node
"""

import queue
import threading
import time

from audio_common_msgs.msg import AudioDataStamped
from delivery_interfaces.msg import DeliveryOrder, DeliveryStop
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Empty, String

from voice_command.order_parser import (
    DEFAULT_COLORS, classify_command, describe_order, grammar_words, parse_order)
from voice_command.recognizers import make_recognizer
from voice_command.segmenter import Segmenter

IDLE, WAIT_ORDER, CONFIRM = 'IDLE', 'WAIT_ORDER', 'CONFIRM'

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class VoiceCommandNode(Node):

    def __init__(self):
        super().__init__('voice_command')
        p = self.declare_parameter
        self.colors = list(p('colors', list(DEFAULT_COLORS)).value)
        self.require_numbers = p('require_numbers', False).value
        self.max_stops = p('max_stops', 6).value
        self.confirm_timeout_s = p('confirm_timeout_s', 20.0).value
        self.mute_s_per_word = p('mute_s_per_word', 0.35).value
        sample_rate = p('sample_rate', 16000).value
        kind = p('recognizer', 'vosk').value

        self.segmenter = Segmenter(
            sample_rate=sample_rate,
            threshold_db=p('threshold_db', -40.0).value,
            end_silence_s=p('end_silence_s', 0.8).value,
            max_utterance_s=p('max_utterance_s', 8.0).value,
            min_utterance_s=p('min_utterance_s', 0.3).value)

        self.recognizer = make_recognizer(
            kind, sample_rate=sample_rate, vocabulary=grammar_words(self.colors),
            vosk_model_path=p('vosk_model_path',
                              '/root/ros2_ws/models/vosk-model-small-en-us-0.15').value,
            whisper_model=p('whisper_model', 'tiny.en').value,
            whisper_device=p('whisper_device', 'auto').value)

        self.order_pub = self.create_publisher(DeliveryOrder, '/delivery_order', LATCHED)
        self.state_pub = self.create_publisher(String, '/voice/state', LATCHED)
        self.transcript_pub = self.create_publisher(String, '/voice/transcript', 10)
        self.say_pub = self.create_publisher(String, '/speech/say', 10)
        self.create_subscription(AudioDataStamped, '/audio', self.on_audio,
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/voice/text_input', self.on_text_input, 10)
        self.create_subscription(Empty, '/voice/listen', lambda _: self.listen(), 10)

        # Audio goes to a worker thread; its text comes back through `results` and is
        # handled on the executor thread by `poll`, so state is only touched there.
        self.utterances = queue.Queue(maxsize=1)
        self.results = queue.Queue()
        self.busy = False
        self.mute_until = 0.0
        self.pending = []
        self.pending_text = ''
        self.state = None
        self.state_since = time.monotonic()
        threading.Thread(target=self.worker, daemon=True).start()
        self.create_timer(0.1, self.poll)

        self.get_logger().info(f'recognizer={self.recognizer.name} colors={self.colors} '
                               f'require_numbers={self.require_numbers}')
        if p('start_listening', True).value:
            self.listen()
        else:
            self.set_state(IDLE)

    # ---- inputs ------------------------------------------------------------------

    def on_audio(self, msg):
        if self.state == IDLE or self.busy or time.monotonic() < self.mute_until:
            self.segmenter.reset()
            return
        utterance = self.segmenter.push(bytes(msg.audio.data))
        if utterance is not None:
            self.busy = True
            self.utterances.put(utterance)

    def on_text_input(self, msg):
        self.results.put(msg.data)

    def worker(self):
        while True:
            pcm = self.utterances.get()
            started = time.monotonic()
            try:
                text = self.recognizer.transcribe(pcm)
            except Exception as e:  # keep listening if one decode fails
                self.get_logger().error(f'recognizer failed: {e}')
                text = ''
            self.get_logger().info(
                f'heard "{text}" ({len(pcm) / 32000:.1f} s audio, '
                f'{time.monotonic() - started:.2f} s to decode)')
            self.results.put(text)

    def poll(self):
        while not self.results.empty():
            self.handle_text(self.results.get())
            self.busy = False
        if (self.state == CONFIRM
                and time.monotonic() - self.state_since > self.confirm_timeout_s):
            self.say('No confirmation heard. Please say the order again.')
            self.set_state(WAIT_ORDER)

    # ---- state machine -------------------------------------------------------------

    def handle_text(self, text):
        text = text.strip()
        if not text or self.state == IDLE:
            return
        self.transcript_pub.publish(String(data=text))

        if self.state == WAIT_ORDER:
            result = parse_order(text, self.colors, self.require_numbers, self.max_stops)
            if not result.ok:
                self.say(result.error + ' Please say the order again.')
                return
            self.pending, self.pending_text = result.stops, text
            self.say(describe_order(result.stops))
            self.set_state(CONFIRM)

        elif self.state == CONFIRM:
            command = classify_command(text)
            if command == 'confirm':
                self.publish_order()
                self.say('Confirmed. Starting delivery.')
                self.set_state(IDLE)
            elif command == 'cancel':
                self.say('Cancelled. Please say the order again.')
                self.set_state(WAIT_ORDER)
            else:
                self.say('Please say confirm or cancel.')

    def publish_order(self):
        msg = DeliveryOrder()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.transcript = self.pending_text
        msg.stops = [DeliveryStop(color=s.color, number=s.number) for s in self.pending]
        self.order_pub.publish(msg)
        self.get_logger().info('order sent: ' + ', '.join(s.spoken() for s in self.pending))

    def listen(self):
        self.pending = []
        self.say('Ready for a delivery order.')
        self.set_state(WAIT_ORDER)

    def set_state(self, state):
        self.state = state
        self.state_since = time.monotonic()
        self.segmenter.reset()
        self.state_pub.publish(String(data=state))
        self.get_logger().info(f'state {state}')

    def say(self, sentence):
        self.get_logger().info(f'say: {sentence}')
        self.say_pub.publish(String(data=sentence))
        # Do not listen while the robot is (probably) still talking.
        self.mute_until = time.monotonic() + self.mute_s_per_word * len(sentence.split())


def main(args=None):
    rclpy.init(args=args)
    node = VoiceCommandNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
