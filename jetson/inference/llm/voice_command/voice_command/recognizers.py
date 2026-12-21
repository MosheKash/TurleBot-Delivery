"""Speech-to-text backends. Each takes S16LE mono PCM bytes and returns lower-case text.

Backends are imported lazily so the node runs without the ones it does not use:
- vosk:    `pip install vosk` + a model folder. Restricted to the command vocabulary.
- whisper: `pip install faster-whisper`. Free-form; meant for the Jetson.
- none:    no audio recognition; use the /voice/text_input topic instead.
"""

import json
from typing import Sequence


class Recognizer:
    name = 'none'

    def transcribe(self, pcm: bytes) -> str:
        return ''


class VoskRecognizer(Recognizer):
    name = 'vosk'

    def __init__(self, model_path: str, sample_rate: int, vocabulary: Sequence[str]):
        from vosk import KaldiRecognizer, Model, SetLogLevel
        SetLogLevel(-1)
        self._model = Model(model_path)
        self._rate = sample_rate
        self._grammar = json.dumps(list(vocabulary))
        self._make = KaldiRecognizer

    def transcribe(self, pcm: bytes) -> str:
        rec = self._make(self._model, self._rate, self._grammar)
        rec.AcceptWaveform(pcm)
        return json.loads(rec.FinalResult()).get('text', '').strip()


class WhisperRecognizer(Recognizer):
    name = 'whisper'

    def __init__(self, model: str, sample_rate: int, vocabulary: Sequence[str],
                 device: str = 'auto'):
        from faster_whisper import WhisperModel
        if sample_rate != 16000:
            raise ValueError('Whisper needs 16 kHz audio')
        self._model = WhisperModel(model, device=device, compute_type='int8')
        # Biases decoding toward the command words.
        words = [w for w in vocabulary if w.isalpha()]
        self._prompt = 'Delivery order: ' + ', '.join(words) + '.'

    def transcribe(self, pcm: bytes) -> str:
        import numpy as np
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        segments, _ = self._model.transcribe(
            audio, language='en', beam_size=1, initial_prompt=self._prompt,
            vad_filter=False, condition_on_previous_text=False)
        return ' '.join(s.text for s in segments).strip().lower()


def make_recognizer(kind: str, *, sample_rate: int, vocabulary: Sequence[str],
                    vosk_model_path: str = '', whisper_model: str = 'tiny.en',
                    whisper_device: str = 'auto') -> Recognizer:
    if kind == 'vosk':
        return VoskRecognizer(vosk_model_path, sample_rate, vocabulary)
    if kind == 'whisper':
        return WhisperRecognizer(whisper_model, sample_rate, vocabulary, whisper_device)
    if kind == 'none':
        return Recognizer()
    raise ValueError(f'unknown recognizer {kind!r} (use vosk, whisper or none)')
