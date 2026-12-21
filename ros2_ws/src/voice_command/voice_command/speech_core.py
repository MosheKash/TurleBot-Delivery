"""Text-to-speech helpers for speech_node (no ROS here, unit tested).

The robot speaks with espeak-ng piped into aplay, so the ALSA device can be chosen:
    espeak-ng -v en-us -s 165 -a 150 --stdout "text" | aplay -q -D default
"""

import re
from typing import List, Tuple

MAX_CHARS = 300


def clean_text(text: str) -> str:
    """One line, no control characters, not too long. '' = nothing to say."""
    text = re.sub(r'[\x00-\x1f\x7f]+', ' ', text or '')
    text = re.sub(r'\s+', ' ', text).strip()
    if len(text) > MAX_CHARS:
        cut = text[:MAX_CHARS]
        text = cut[:cut.rfind(' ')] if ' ' in cut else cut
    return text


def commands(text: str, voice: str = 'en-us', speed_wpm: int = 165, amplitude: int = 150,
             device: str = 'default') -> Tuple[List[str], List[str]]:
    """(espeak-ng argv, aplay argv). The text is one argument, never parsed by a shell;
    '--' keeps a sentence that starts with '-' from being read as an option."""
    espeak = ['espeak-ng', '-v', voice, '-s', str(int(speed_wpm)), '-a', str(int(amplitude)),
              '--stdout', '--', text]
    aplay = ['aplay', '-q', '-D', device]
    return espeak, aplay


def mixer_command(device: str, percent: int, control: str = 'PCM'):
    """amixer argv that sets the speaker's own volume, or None (percent < 0, or no CARD=
    in the device name). Some USB speakers reset when their amplifier is at full volume
    on weak USB power, and they come back at full volume, so this is set before each
    sentence."""
    m = re.search(r'CARD=([^,]+)', device or '')
    if percent < 0 or not m:
        return None
    return ['amixer', '-q', '-c', m.group(1), 'sset', control, f'{int(percent)}%']
