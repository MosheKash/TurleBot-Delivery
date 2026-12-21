"""Speech node (runs on the Pi, next to the speaker): the robot reads /speech/say out loud.

Inputs:   /speech/say (std_msgs/String)       sentences, from order_manager (and others)
Outputs:  /speech/speaking (std_msgs/Bool, latched)  true while talking; voice_command_node
              ignores the microphone meanwhile so the robot does not hear itself

Sentences are spoken in order on a worker thread with espeak-ng | aplay. If more than
max_queue are waiting, the oldest are dropped. Without espeak-ng (or with enabled: false)
the sentences are only logged.

Parameters: enabled, voice, speed_wpm, amplitude (0-200), device (ALSA, e.g. default or
plughw:CARD=Device,DEV=0), max_queue, mixer_percent (speaker's own volume, set with amixer
before each sentence; -1 = leave alone).
"""

import queue
import shutil
import subprocess
import threading

import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String

from voice_command.speech_core import clean_text, commands, mixer_command

LATCHED = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                     durability=DurabilityPolicy.TRANSIENT_LOCAL)


class SpeechNode(Node):

    def __init__(self):
        super().__init__('speech')
        p = self.declare_parameter
        self.enabled = p('enabled', True).value
        self.voice = p('voice', 'en-us').value
        self.speed = p('speed_wpm', 165).value
        self.amplitude = p('amplitude', 150).value
        self.device = p('device', 'default').value
        self.max_queue = p('max_queue', 5).value
        self.mixer = mixer_command(self.device, p('mixer_percent', -1).value)

        missing = [t for t in ('espeak-ng', 'aplay') if shutil.which(t) is None]
        if self.enabled and missing:
            self.get_logger().warn(f'{", ".join(missing)} not installed: only logging speech')
            self.enabled = False

        self.speaking_pub = self.create_publisher(Bool, '/speech/speaking', LATCHED)
        self.speaking_pub.publish(Bool(data=False))
        self.create_subscription(String, '/speech/say', self.on_say, 10)
        self.sentences = queue.Queue()
        threading.Thread(target=self.worker, daemon=True).start()
        self.get_logger().info(
            f'speech {"on" if self.enabled else "off (log only)"}: voice {self.voice}, '
            f'{self.speed} wpm, device {self.device}')

    def on_say(self, msg):
        text = clean_text(msg.data)
        if not text:
            return
        self.get_logger().info(f'say: {text}')
        if not self.enabled:
            return
        while self.sentences.qsize() >= self.max_queue:
            try:
                dropped = self.sentences.get_nowait()
                self.get_logger().warn(f'speech queue full, dropped: {dropped}')
            except queue.Empty:
                break
        self.sentences.put(text)

    def worker(self):
        while True:
            text = self.sentences.get()
            self.speaking_pub.publish(Bool(data=True))
            try:
                self.speak(text)
            except Exception as e:  # keep running if the speaker is unplugged
                self.get_logger().error(f'speaking failed: {e}', throttle_duration_sec=10.0)
            if self.sentences.empty():
                self.speaking_pub.publish(Bool(data=False))

    def speak(self, text):
        if self.mixer:
            subprocess.run(self.mixer, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=5)
        espeak_cmd, aplay_cmd = commands(text, self.voice, self.speed, self.amplitude,
                                         self.device)
        espeak = subprocess.Popen(espeak_cmd, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL)
        aplay = subprocess.Popen(aplay_cmd, stdin=espeak.stdout, stderr=subprocess.PIPE)
        espeak.stdout.close()           # aplay owns the pipe now
        _, err = aplay.communicate(timeout=60)
        espeak.wait(timeout=5)
        if aplay.returncode != 0:
            raise RuntimeError(f'aplay -D {self.device}: '
                               f'{err.decode(errors="replace").strip()[:200]}')


def main():
    rclpy.init()
    node = SpeechNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
