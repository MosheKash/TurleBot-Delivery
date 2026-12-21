"""Make the noisy copy of every clean TTS clip: robot noise at 10 dB SNR.

  python make_noisy2.py   (Test F: audio2_clean -> audio2_noisy)
Noise = motor whine (harmonics of a slowly wandering 180-260 Hz tone) + wheel/floor rumble
(brown noise) + fan hiss (white noise, low-passed). 0.3 s of noise is added before and after
the speech, like a clip cut by the voice segmenter. Fixed seed, so every run gives the same files.
Output: data/audio2_noisy/<case>_<voice>.wav
"""
import glob
import os
import wave

import numpy as np
from scipy.signal import butter, lfilter

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
SNR_DB = 10.0


def read(path):
    with wave.open(path) as w:
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768


def write(path, x):
    x = np.clip(x, -1, 1)
    with wave.open(path, 'wb') as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((x * 32767).astype(np.int16).tobytes())


def robot_noise(n, rng):
    t = np.arange(n) / SR
    f0 = 220 + 40 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    whine = sum((0.6 / k) * np.sin(k * phase) for k in range(1, 6))
    brown = np.cumsum(rng.normal(0, 1, n))
    brown = lfilter(*butter(2, 30 / (SR / 2), 'high'), brown)
    brown /= np.std(brown) + 1e-9
    hiss = lfilter(*butter(2, 5000 / (SR / 2)), rng.normal(0, 1, n))
    hiss /= np.std(hiss) + 1e-9
    noise = 0.5 * whine / np.std(whine) + 0.7 * brown + 0.3 * hiss
    return noise / np.std(noise)


def main():
    rng = np.random.default_rng(408)
    out = os.path.join(HERE, 'data', 'audio2_noisy')
    os.makedirs(out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(HERE, 'data', 'audio2_clean', '*.wav')))
    for f in files:
        speech = read(f)
        if len(speech) == 0:
            # the empty-text case ("silence"): 1.5 s of faint room hiss in the clean set
            speech = np.random.default_rng(56).normal(0, 0.0005, int(1.5 * SR))
            write(f, speech)
            speech = np.zeros_like(speech)
        pad = int(0.3 * SR)
        speech = np.concatenate([np.zeros(pad), speech, np.zeros(pad)])
        active = speech[np.abs(speech) > 0.01]
        p_speech = np.mean(active ** 2) if len(active) else 0.05 ** 2   # no speech: typical level
        noise = robot_noise(len(speech), rng) * np.sqrt(p_speech / 10 ** (SNR_DB / 10))
        write(os.path.join(out, os.path.basename(f)), speech + noise)
    print(f'{len(files)} noisy clips at {SNR_DB:.0f} dB SNR -> {out}')


if __name__ == '__main__':
    main()

