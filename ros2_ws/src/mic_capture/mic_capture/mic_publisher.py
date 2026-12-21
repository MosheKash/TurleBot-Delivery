"""Stream the USB mic to ROS 2.

Captures mono S16LE audio with arecord, downsamples it (48 kHz -> 16 kHz by
default, the rate Whisper expects) and publishes fixed-size chunks.

Topics:
  audio        audio_common_msgs/AudioDataStamped  raw S16LE mono PCM chunks
  audio_info   audio_common_msgs/AudioInfo         format, latched (transient local)
  audio_level  std_msgs/Float32                    RMS level of each chunk in dBFS
"""

import subprocess
import threading
import time

import numpy as np
import rclpy
from audio_common_msgs.msg import AudioDataStamped, AudioInfo
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import Float32


def lowpass_taps(num_taps, cutoff):
    """Windowed-sinc low-pass FIR. cutoff is in cycles/sample (0..0.5)."""
    n = np.arange(num_taps) - (num_taps - 1) / 2
    taps = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(num_taps)
    return taps / taps.sum()


class Decimator:
    """Streaming low-pass + integer decimation that keeps filter state across chunks."""

    def __init__(self, factor, num_taps=97):
        self.factor = factor
        if factor == 1:
            return
        # Pass band up to 90% of the output Nyquist frequency
        self.taps = lowpass_taps(num_taps, 0.45 / factor)
        self.history = np.zeros(num_taps - 1)

    def process(self, samples):
        if self.factor == 1:
            return samples
        x = np.concatenate((self.history, samples))
        self.history = x[-(len(self.taps) - 1):]
        y = np.convolve(x, self.taps, mode='valid')
        return y[::self.factor]


class MicPublisher(Node):

    def __init__(self):
        super().__init__('mic_publisher')
        self.device = self.declare_parameter('device', 'hw:CARD=Device,DEV=0').value
        self.capture_rate = self.declare_parameter('capture_rate', 48000).value
        self.sample_rate = self.declare_parameter('sample_rate', 16000).value
        self.chunk_ms = self.declare_parameter('chunk_ms', 100).value
        self.frame_id = self.declare_parameter('frame_id', 'mic').value
        self.gain = self.declare_parameter('gain', 1.0).value

        if self.capture_rate % self.sample_rate:
            raise ValueError('capture_rate must be an integer multiple of sample_rate')
        factor = self.capture_rate // self.sample_rate
        self.decimator = Decimator(factor)
        # Whole output samples per chunk so the decimation phase stays aligned
        out_frames = self.sample_rate * self.chunk_ms // 1000
        self.chunk_bytes = out_frames * factor * 2

        self.audio_pub = self.create_publisher(AudioDataStamped, 'audio', 10)
        self.level_pub = self.create_publisher(Float32, 'audio_level', 10)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.info_pub = self.create_publisher(AudioInfo, 'audio_info', latched)
        self.info_pub.publish(AudioInfo(
            channels=1, sample_rate=self.sample_rate, sample_format='S16LE',
            bitrate=self.sample_rate * 16, coding_format='wave'))

        self.proc = None
        self.running = True
        self.thread = threading.Thread(target=self.capture_loop, daemon=True)
        self.thread.start()
        self.get_logger().info(
            f'Mic {self.device}: {self.capture_rate} Hz -> {self.sample_rate} Hz, '
            f'{self.chunk_ms} ms chunks on /audio')

    def start_arecord(self):
        cmd = ['arecord', '-q', '-D', self.device, '-f', 'S16_LE', '-c', '1',
               '-r', str(self.capture_rate), '-t', 'raw']
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def capture_loop(self):
        silent_since = None
        chunk_period = Duration(nanoseconds=self.chunk_ms * 1_000_000)
        while self.running:
            self.proc = self.start_arecord()
            while self.running:
                data = self.proc.stdout.read(self.chunk_bytes)
                if len(data) < self.chunk_bytes:
                    break
                raw = np.frombuffer(data, dtype=np.int16).astype(np.float64)
                out = self.decimator.process(raw) * self.gain
                pcm = np.clip(np.round(out), -32768, 32767).astype(np.int16)

                msg = AudioDataStamped()
                # Stamp marks the start of the chunk
                msg.header.stamp = (self.get_clock().now() - chunk_period).to_msg()
                msg.header.frame_id = self.frame_id
                msg.audio.data = pcm.tobytes()
                self.audio_pub.publish(msg)

                rms = np.sqrt(np.mean(out ** 2))
                self.level_pub.publish(Float32(data=float(20 * np.log10(max(rms, 1e-3) / 32768))))

                # All-zero samples mean the receiver has no signal (transmitter off/unpaired)
                if not raw.any():
                    silent_since = silent_since or time.monotonic()
                    if time.monotonic() - silent_since > 5:
                        self.get_logger().warn(
                            'Mic is sending digital silence; is the transmitter on?',
                            throttle_duration_sec=30)
                else:
                    silent_since = None

            if not self.running:
                break
            err = self.proc.stderr.read().decode(errors='replace').strip()
            self.proc.kill()
            self.get_logger().error(f'arecord stopped ({err or "no output"}); retrying in 2 s')
            time.sleep(2)

    def destroy_node(self):
        self.running = False
        if self.proc:
            self.proc.kill()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = MicPublisher()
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
