"""Cut a stream of S16LE mono audio chunks into utterances with a simple energy gate.

Pure Python (no ROS, no numpy) so it can be unit tested anywhere.
"""

from array import array
import math
from typing import List, Optional

# Durations are sums of chunk lengths; allow for float rounding (8 x 0.1 < 0.8).
_EPS = 1e-6


def chunk_dbfs(pcm: bytes) -> float:
    """RMS level of a S16LE chunk in dBFS (-100 for silence)."""
    samples = array('h')
    samples.frombytes(pcm[:len(pcm) - len(pcm) % 2])
    if not samples:
        return -100.0
    rms = math.sqrt(sum(s * s for s in samples) / len(samples))
    return 20.0 * math.log10(rms / 32768.0) if rms > 0 else -100.0


class Segmenter:
    """Feed chunks with push(); it returns the utterance bytes when one ends.

    Speech starts after `start_chunks` chunks in a row above `threshold_db`.
    It ends after `end_silence_s` below the threshold, or at `max_utterance_s`.
    `pre_roll_s` of audio before the start is kept so the first word is not clipped.
    Utterances shorter than `min_utterance_s` (clicks, bumps) are dropped.
    """

    def __init__(self, sample_rate: int = 16000, threshold_db: float = -40.0,
                 start_chunks: int = 2, end_silence_s: float = 0.8,
                 max_utterance_s: float = 8.0, min_utterance_s: float = 0.3,
                 pre_roll_s: float = 0.3):
        self.bytes_per_s = sample_rate * 2
        self.threshold_db = threshold_db
        self.start_chunks = start_chunks
        self.end_silence_s = end_silence_s
        self.max_utterance_s = max_utterance_s
        self.min_utterance_s = min_utterance_s
        self.pre_roll_s = pre_roll_s
        self.reset()

    def reset(self) -> None:
        self._pre: List[bytes] = []
        self._buf: List[bytes] = []
        self._loud_run = 0
        self._silence_s = 0.0
        self.in_speech = False

    def push(self, pcm: bytes) -> Optional[bytes]:
        loud = chunk_dbfs(pcm) > self.threshold_db
        chunk_s = len(pcm) / self.bytes_per_s

        if not self.in_speech:
            self._pre.append(pcm)
            self._loud_run = self._loud_run + 1 if loud else 0
            if self._loud_run >= self.start_chunks:
                self.in_speech = True
                # Keep the loud chunks plus the pre-roll before them.
                keep_s = self.pre_roll_s + self._loud_run * chunk_s
                self._buf = self._tail(self._pre, keep_s)
                self._pre = []
                self._silence_s = 0.0
            else:
                self._pre = self._tail(self._pre, self.pre_roll_s + self.start_chunks * chunk_s)
            return None

        self._buf.append(pcm)
        self._silence_s = 0.0 if loud else self._silence_s + chunk_s
        length_s = sum(len(b) for b in self._buf) / self.bytes_per_s
        if (self._silence_s >= self.end_silence_s - _EPS
                or length_s >= self.max_utterance_s - _EPS):
            utterance = b''.join(self._buf)
            self.reset()
            speech_s = len(utterance) / self.bytes_per_s - self._silence_cut(length_s)
            return utterance if speech_s >= self.min_utterance_s else None
        return None

    def _silence_cut(self, length_s: float) -> float:
        return 0.0 if length_s >= self.max_utterance_s else self.end_silence_s

    def _tail(self, chunks: List[bytes], seconds: float) -> List[bytes]:
        out: List[bytes] = []
        total = 0.0
        for c in reversed(chunks):
            if total >= seconds - _EPS:
                break
            out.append(c)
            total += len(c) / self.bytes_per_s
        return list(reversed(out))
