"""Voice command node (runs on the Jetson): speech in, one validated command out.

Always listening. Each utterance goes: segmenter -> recognizer (Whisper, via jetson/inference/llm/whisper_server.py) ->
CommandParser (keyword stop -> rules -> LLM) -> /voice/command.
It does not keep mission state; order_manager on the Pi does, and sends the
current situation back on /mission/context so the LLM understands "skip the blue one".

Inputs:   /audio (audio_common_msgs/AudioDataStamped, S16LE mono 16 kHz, from mic_capture)
          /voice/text_input (std_msgs/String)  typed text, skips the recognizer (testing)
          /mission/context (std_msgs/String, latched)  from order_manager
          /speech/say (std_msgs/String)        the robot is about to talk: mic ignored
          /speech/speaking (std_msgs/Bool)     from speech_node: mic ignored while true,
                                               and for mute_tail_s after
Outputs:  /voice/command (delivery_interfaces/VoiceCommand); intent "none" is not published
          /voice/transcript (std_msgs/String)  every recognized utterance
"""

import queue
import threading
import time

from audio_common_msgs.msg import AudioDataStamped
from delivery_interfaces.msg import DeliveryStop, VoiceCommand
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Bool, String

from voice_command.command_parser import (
    DEFAULT_CHAIN, DEFAULT_KEYS_FILE, CommandParser, LlmClient, cloud_chain, keyword_command,
    rejection_reason, split_color_words)
from voice_command.order_parser import DEFAULT_COLORS, grammar_words
from voice_command.recognizers import make_recognizer
from voice_command.segmenter import Segmenter

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class VoiceCommandNode(Node):

    def __init__(self):
        super().__init__('voice_command')
        p = self.declare_parameter
        colors = list(p('colors', list(DEFAULT_COLORS)).value)
        max_stops = p('max_stops', 6).value
        sample_rate = p('sample_rate', 16000).value
        self.mute_s_per_word = p('mute_s_per_word', 0.0).value
        self.mute_tail_s = p('mute_tail_s', 0.4).value

        self.segmenter = Segmenter(
            sample_rate=sample_rate,
            threshold_db=p('threshold_db', -40.0).value,
            end_silence_s=p('end_silence_s', 0.8).value,
            max_utterance_s=p('max_utterance_s', 8.0).value,
            min_utterance_s=p('min_utterance_s', 0.3).value)
        self.recognizer = make_recognizer(
            p('recognizer', 'http').value, sample_rate=sample_rate,
            vocabulary=grammar_words(colors),
            vosk_model_path=p('vosk_model_path', '').value,
            whisper_model=p('whisper_model', 'base.en').value,
            whisper_device=p('whisper_device', 'auto').value,
            whisper_url=p('whisper_url', 'http://127.0.0.1:8090').value)
        llm_url = p('llm_url', 'cloud').value
        llm_timeout = p('llm_timeout_s', 3.0).value
        llm_chain = p('llm_chain', DEFAULT_CHAIN).value
        keys_file = p('llm_keys_file', DEFAULT_KEYS_FILE).value
        self.no_llm_say = p('no_llm_say', 'Sorry, I have no connection. Please repeat.').value
        # Say no_llm_say at most this often (an outage + lab chatter = many failed sentences)
        self.no_llm_say_every_s = p('no_llm_say_every_s', 10.0).value
        # A sentence that waited longer than this for the LLM is dropped, not acted on late
        self.max_text_age_s = p('max_text_age_s', 10.0).value
        llm_cooldown = p('llm_offline_cooldown_s', 10.0).value
        self.last_no_llm_say = -1e9
        if llm_url.lower() in ('', 'none', 'off'):
            llm, llm_url = None, ''
        elif llm_url.lower() == 'cloud':
            # Free cloud APIs, first = preferred (Gemini, then Groq); keys from keys_file
            llm = cloud_chain(llm_chain, keys_file, llm_timeout, cooldown_s=llm_cooldown)
            llm_url = 'cloud ' + llm.name
        else:
            llm = LlmClient(llm_url, p('llm_model', 'local').value, llm_timeout)
        self.parser = CommandParser(colors, llm, max_stops)

        self.command_pub = self.create_publisher(VoiceCommand, '/voice/command', 10)
        self.say_pub = self.create_publisher(String, '/speech/say', 10)
        self.transcript_pub = self.create_publisher(String, '/voice/transcript', 10)
        self.create_subscription(AudioDataStamped, '/audio', self.on_audio,
                                 qos_profile_sensor_data)
        self.create_subscription(String, '/voice/text_input',
                                 lambda m: self.route_text(m.data), 10)
        self.create_subscription(String, '/mission/context', self.on_context, LATCHED)
        self.create_subscription(String, '/speech/say', self.on_say, 10)
        self.create_subscription(Bool, '/speech/speaking', self.on_speaking, LATCHED)

        # Audio is decoded and parsed on a worker thread so callbacks never block.
        self.mission_context = 'There is no current order.'
        self.mute_until = 0.0
        self.utterances = queue.Queue(maxsize=2)
        self.texts = queue.Queue()       # (text, monotonic time heard), parsed in order
        self.publish_lock = threading.Lock()
        threading.Thread(target=self.audio_worker, daemon=True).start()
        threading.Thread(target=self.text_worker, daemon=True).start()
        self.get_logger().info(f'recognizer={self.recognizer.name} llm={llm_url or "off"} '
                               f'colors={colors}')

    def on_context(self, msg):
        self.mission_context = msg.data

    def on_say(self, msg):
        self.mute_until = max(self.mute_until,
                              time.monotonic() + self.mute_s_per_word * len(msg.data.split()))

    def on_speaking(self, msg):
        if msg.data:
            # Capped, so a speech_node that dies mid-sentence cannot mute the mic for good.
            self.mute_until = time.monotonic() + 30.0
        else:
            self.mute_until = time.monotonic() + self.mute_tail_s

    def on_audio(self, msg):
        if time.monotonic() < self.mute_until:
            self.segmenter.reset()
            return
        utterance = self.segmenter.push(bytes(msg.audio.data))
        if utterance is None:
            return
        try:
            self.utterances.put_nowait(utterance)
        except queue.Full:
            self.get_logger().warn('still decoding earlier speech; dropped an utterance')

    def audio_worker(self):
        while True:
            pcm = self.utterances.get()
            started = time.monotonic()
            try:
                text = self.recognizer.transcribe(pcm)
            except Exception as e:  # keep listening if one decode fails
                self.get_logger().error(f'recognizer failed: {e}')
                continue
            self.get_logger().info(f'heard "{text}" ({len(pcm) / 32000:.1f} s audio, '
                                   f'{time.monotonic() - started:.2f} s to decode)')
            if text:
                self.route_text(text)

    def route_text(self, text):
        """A short "stop" acts at once, even while the LLM is busy with an earlier sentence;
        everything else is parsed in the order it was heard."""
        text = text.strip()
        if not text:
            return
        cmd = keyword_command(split_color_words(text, self.parser.colors))
        if cmd is not None:
            self.transcript_pub.publish(String(data=text))
            self.get_logger().info(f'"{text}" -> {cmd.intent} via {cmd.source} (immediate)')
            self.publish_command(cmd, text)
            return
        self.texts.put((text, time.monotonic()))

    def text_worker(self):
        while True:
            text, heard = self.texts.get()
            age = time.monotonic() - heard
            if self.max_text_age_s > 0 and age > self.max_text_age_s:
                self.get_logger().warn(f'dropped "{text}": waited {age:.1f} s for the LLM '
                                       f'(max_text_age_s {self.max_text_age_s:.0f})')
                continue
            self.handle_text(text)

    def handle_text(self, text):
        self.transcript_pub.publish(String(data=text))
        cmd = self.parser.parse(text, self.mission_context)
        detail = f' ({cmd.error})' if cmd.error else ''
        self.get_logger().info(f'"{text}" -> {cmd.intent} '
                               f'{[s.spoken() for s in cmd.stops]} via {cmd.source} '
                               f'in {cmd.parse_time_s:.2f} s{detail}')
        if cmd.intent == 'none':
            if cmd.error and cmd.error.startswith('LLM request failed') and self.no_llm_say:
                now = time.monotonic()
                if now - self.last_no_llm_say >= self.no_llm_say_every_s:
                    self.last_no_llm_say = now
                    self.say_pub.publish(String(data=self.no_llm_say))   # all LLMs failed
                return
            # An order that cannot be used (house twice, no such color): say why, not silence
            reason = rejection_reason(cmd, text, self.parser.colors, self.parser.max_stops)
            if reason:
                self.get_logger().info(f'say: {reason}')
                self.say_pub.publish(String(data=reason))
            return
        self.publish_command(cmd, text)

    def publish_command(self, cmd, text):
        msg = VoiceCommand()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.intent = cmd.intent
        msg.stops = [DeliveryStop(color=s.color, number=s.number) for s in cmd.stops]
        msg.position = cmd.position
        msg.transcript = text
        msg.source = cmd.source
        msg.parse_time_s = float(cmd.parse_time_s)
        with self.publish_lock:      # called from two worker threads
            self.command_pub.publish(msg)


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
