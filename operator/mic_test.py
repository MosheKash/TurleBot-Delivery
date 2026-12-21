#!/usr/bin/env python3
"""Interactive terminal microphone test for the TurtleBot.

Shows a live level meter for an ALSA capture device, and can record a short
clip and play it back.  Needs only python3, numpy and alsa-utils (arecord/aplay).

    python3 mic_test.py            # first capture device found
    python3 mic_test.py hw:2,0     # a specific ALSA device
    python3 mic_test.py --list     # list capture devices

Keys:  r = record 3 s clip   p = play clip   q = quit
"""
import curses
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

RATE = 16000
CHUNK = 800  # 50 ms of audio per meter update
CLIP = os.path.join(tempfile.gettempdir(), "mic_test_clip.wav")


def capture_devices():
    out = subprocess.run(["arecord", "-l"], capture_output=True, text=True).stdout
    return [(f"plughw:{c},{d}", name)
            for c, d, name in re.findall(r"card (\d+): .*?\[(?:.*?)\], device (\d+): (.*)", out)]


def open_stream(device):
    return subprocess.Popen(
        ["arecord", "-q", "-D", device, "-f", "S16_LE", "-c", "1", "-r", str(RATE), "-t", "raw"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def to_db(x):
    return 20 * np.log10(max(x, 1e-6) / 32768.0)


def main(stdscr, device, name):
    curses.curs_set(0)
    stdscr.nodelay(True)
    curses.use_default_colors()
    for i, c in enumerate((curses.COLOR_GREEN, curses.COLOR_YELLOW, curses.COLOR_RED), 1):
        curses.init_pair(i, c, -1)

    proc = open_stream(device)
    peak_hold, peak_time, loudest = -90.0, 0.0, -90.0
    status = "Speak into the mic, or tap it - the bar should move."

    while True:
        key = stdscr.getch()
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            proc.kill()
            stdscr.addstr(0, 0, "Recording 3 s... ".ljust(60))
            stdscr.refresh()
            subprocess.run(["arecord", "-q", "-D", device, "-f", "S16_LE", "-c", "1",
                            "-r", str(RATE), "-d", "3", CLIP])
            proc = open_stream(device)
            status = f"Saved {CLIP}. Press p to play it back."
        if key == ord("p"):
            if os.path.exists(CLIP):
                r = subprocess.run(["aplay", "-q", CLIP], capture_output=True, text=True)
                status = "Played clip." if r.returncode == 0 else "aplay failed: " + r.stderr.strip()[:60]
            else:
                status = "No clip yet - press r first."

        raw = proc.stdout.read(CHUNK * 2)
        if len(raw) < CHUNK * 2:
            err = proc.stderr.read().decode().strip()
            raise SystemExit(f"arecord stopped: {err or 'no data'}")
        samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
        rms_db = to_db(np.sqrt(np.mean(samples ** 2)))
        pk_db = to_db(np.abs(samples).max())
        loudest = max(loudest, pk_db)
        now = time.time()
        if pk_db > peak_hold or now - peak_time > 1.5:
            peak_hold, peak_time = pk_db, now

        h, w = stdscr.getmaxyx()
        width = max(10, w - 14)
        frac = lambda db: min(1.0, max(0.0, (db + 60) / 60))  # -60..0 dBFS
        filled, hold = int(frac(rms_db) * width), int(frac(peak_hold) * (width - 1))

        stdscr.erase()
        stdscr.addstr(0, 0, f"Mic test - {name} ({device}) @ {RATE} Hz"[:w - 1], curses.A_BOLD)
        stdscr.addstr(2, 0, "Level ")
        for i in range(width):
            pos = i / width
            color = curses.color_pair(3 if pos > 0.9 else 2 if pos > 0.7 else 1)
            ch = "█" if i < filled else ("|" if i == hold else "·")
            stdscr.addstr(2, 6 + i, ch, color)
        stdscr.addstr(3, 0, f"RMS {rms_db:6.1f} dBFS   peak {pk_db:6.1f} dBFS   loudest {loudest:6.1f} dBFS"[:w - 1])
        verdict = ("CLIPPING - too loud" if pk_db > -1 else
                   "signal detected" if rms_db > -45 else "quiet / silence")
        stdscr.addstr(5, 0, f"Status: {verdict}"[:w - 1])
        stdscr.addstr(6, 0, status[:w - 1])
        stdscr.addstr(8, 0, "[r] record 3 s   [p] play back   [q] quit"[:w - 1], curses.A_DIM)
        stdscr.refresh()

    proc.kill()


if __name__ == "__main__":
    devs = capture_devices()
    if "--list" in sys.argv:
        for d, n in devs:
            print(f"{d}\t{n}")
        sys.exit(0)
    if len(sys.argv) > 1:
        device, name = sys.argv[1], sys.argv[1]
    elif devs:
        device, name = devs[0]
    else:
        sys.exit("No capture devices found (arecord -l is empty). Is the mic plugged in?")
    curses.wrapper(main, device, name)
