from array import array
import math

from voice_command.segmenter import Segmenter, chunk_dbfs

RATE = 16000
CHUNK = 1600  # 100 ms


def tone(amplitude=8000):
    return array('h', (int(amplitude * math.sin(2 * math.pi * 440 * i / RATE))
                       for i in range(CHUNK))).tobytes()


def silence():
    return bytes(CHUNK * 2)


def feed(seg, chunks):
    return [u for u in (seg.push(c) for c in chunks) if u is not None]


def test_dbfs():
    assert chunk_dbfs(silence()) == -100.0
    # Sine RMS = amplitude / sqrt(2): 20 * log10(5657 / 32768) = -15.26 dBFS
    assert abs(chunk_dbfs(tone()) - -15.26) < 0.05


def test_one_utterance_with_pre_roll():
    seg = Segmenter(sample_rate=RATE)
    out = feed(seg, [silence()] * 10 + [tone()] * 10 + [silence()] * 10)
    assert len(out) == 1
    # 0.3 s pre-roll + 1.0 s speech + 0.8 s trailing silence
    assert abs(len(out[0]) / (RATE * 2) - 2.1) < 0.051


def test_single_click_ignored():
    seg = Segmenter(sample_rate=RATE)
    assert feed(seg, [silence()] * 5 + [tone()] + [silence()] * 20) == []


def test_short_burst_dropped():
    seg = Segmenter(sample_rate=RATE, min_utterance_s=0.5)
    assert feed(seg, [tone()] * 2 + [silence()] * 10) == []


def test_max_length_cuts():
    seg = Segmenter(sample_rate=RATE, max_utterance_s=2.0)
    out = feed(seg, [tone()] * 50)
    assert len(out) >= 2
    assert all(len(u) / (RATE * 2) <= 2.0 + 1e-6 for u in out)


def test_two_utterances():
    seg = Segmenter(sample_rate=RATE)
    out = feed(seg, ([tone()] * 5 + [silence()] * 10) * 2)
    assert len(out) == 2
