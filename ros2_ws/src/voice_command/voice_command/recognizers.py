"""Speech-to-text backends. Each takes S16LE mono PCM bytes and returns lower-case text.

Backends are imported lazily so the node runs without the ones it does not use:
- http:           send audio to jetson/inference/llm/whisper_server.py (default on the Jetson: the ROS
                  container cannot load the GPU PyTorch, which is built for host Python 3.8).
- whisper:        openai-whisper (PyTorch, CUDA) inside this process.
- faster_whisper: `pip install faster-whisper`. Faster, but hard to get CUDA on Jetson.
- vosk:           `pip install vosk` + a model folder. Restricted to the command vocabulary.
- none:           no audio recognition; use the /voice/text_input topic instead.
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


class OpenAiWhisperRecognizer(Recognizer):
    """openai-whisper on PyTorch: the version that runs on the Jetson GPU (host venv, docs/setup.md)."""
    name = 'openai_whisper'

    def __init__(self, model: str, sample_rate: int, vocabulary: Sequence[str],
                 device: str = 'cuda', no_speech_max: float = 0.6, logprob_min: float = -1.0):
        import whisper
        if sample_rate != 16000:
            raise ValueError('Whisper needs 16 kHz audio')
        self._model = whisper.load_model(model, device=device)
        self._fp16 = device == 'cuda'
        self._no_speech_max = no_speech_max
        self._logprob_min = logprob_min
        words = [w for w in vocabulary if w.isalpha()]
        self._prompt = 'Delivery robot commands: ' + ', '.join(words) + '.'

    def transcribe(self, pcm: bytes) -> str:
        import numpy as np
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        result = self._model.transcribe(
            audio, language='en', fp16=self._fp16, initial_prompt=self._prompt,
            condition_on_previous_text=False, temperature=0.0)
        # Whisper writes things like "Thank you." for noise; drop segments it
        # itself thinks are not speech.
        kept = [s['text'] for s in result['segments']
                if not (s['no_speech_prob'] > self._no_speech_max
                        and s['avg_logprob'] < self._logprob_min)]
        return ' '.join(kept).strip()


class HttpRecognizer(Recognizer):
    """Sends audio to jetson/inference/llm/whisper_server.py (Whisper running on the host GPU)."""
    name = 'http'

    def __init__(self, url: str, timeout_s: float = 10.0):
        self.url = url.rstrip('/') + '/transcribe'
        self.timeout_s = timeout_s

    def transcribe(self, pcm: bytes) -> str:
        import urllib.request
        req = urllib.request.Request(self.url, pcm, {'Content-Type': 'application/octet-stream'})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            return json.loads(resp.read()).get('text', '').strip()


def make_recognizer(kind: str, *, sample_rate: int, vocabulary: Sequence[str],
                    vosk_model_path: str = '', whisper_model: str = 'base.en',
                    whisper_device: str = 'auto',
                    whisper_url: str = 'http://127.0.0.1:8090') -> Recognizer:
    if kind == 'http':
        return HttpRecognizer(whisper_url)
    if kind == 'vosk':
        return VoskRecognizer(vosk_model_path, sample_rate, vocabulary)
    if kind == 'whisper':
        device = 'cuda' if whisper_device == 'auto' else whisper_device
        return OpenAiWhisperRecognizer(whisper_model, sample_rate, vocabulary, device)
    if kind == 'faster_whisper':
        return WhisperRecognizer(whisper_model, sample_rate, vocabulary, whisper_device)
    if kind == 'none':
        return Recognizer()
    raise ValueError(f'unknown recognizer {kind!r} '
                     '(use http, whisper, faster_whisper, vosk or none)')
