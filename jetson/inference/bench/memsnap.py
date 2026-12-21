"""Append one memory snapshot (JSON line) to a file.

  python3 memsnap.py OUT.jsonl LABEL
System numbers from /proc/meminfo (MiB): used = MemTotal - MemAvailable, swap used, file
cache, NvMap (GPU buffers the L4T kernel tracks). Per process: resident memory (RSS, MiB) of
the benchmark processes and of the desktop.
"""
import json
import os
import sys
import time

WATCH = {'llama-server': 'llm', 'whisper-server': 'whisper', 'clipseg_worker.py': 'clipseg',
         'whisper_cpp_adapter.py': 'adapter', 'gnome-shell': 'desktop', 'Xorg': 'desktop'}


def meminfo():
    m = {}
    for line in open('/proc/meminfo'):
        k, v = line.split(':')
        m[k] = int(v.split()[0]) / 1024
    return m


def procs():
    out = {}
    for pid in os.listdir('/proc'):
        if not pid.isdigit():
            continue
        try:
            cmd = open(f'/proc/{pid}/cmdline', 'rb').read().replace(b'\0', b' ').decode(errors='replace')
            name = open(f'/proc/{pid}/comm').read().strip()
            rss = 0
            for line in open(f'/proc/{pid}/status'):
                if line.startswith('VmRSS'):
                    rss = int(line.split()[1]) / 1024
        except OSError:
            continue
        for key, label in WATCH.items():
            if key == name or (key.endswith('.py') and key in cmd):
                out[label] = round(out.get(label, 0) + rss, 1)
    return out


def main():
    m = meminfo()
    snap = {'t': time.time(), 'label': sys.argv[2],
            'total': round(m['MemTotal']), 'avail': round(m['MemAvailable']),
            'used': round(m['MemTotal'] - m['MemAvailable']),
            'swap_used': round(m['SwapTotal'] - m['SwapFree']),
            'cached': round(m.get('Cached', 0)), 'nvmap': round(m.get('NvMapMemUsed', 0)),
            'rss': procs()}
    with open(sys.argv[1], 'a') as f:
        f.write(json.dumps(snap) + '\n')
    print(f"[mem] {snap['label']:14s} used {snap['used']} MiB  avail {snap['avail']}  "
          f"swap {snap['swap_used']}  rss {snap['rss']}", flush=True)


if __name__ == '__main__':
    main()
