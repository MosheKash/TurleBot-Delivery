# Voice orders (`mic_capture`, `voice_command`)

```
wireless mic ─USB─> Pi: mic_capture ──/audio (16 kHz)──> Jetson: voice_command_node
                                                           segmenter → whisper.cpp → keyword / rules / LLM
Pi: order_manager <──/voice/command─────────────────────────┘
      │ read back, wait for "confirm", track the order
      ├─/delivery_order, /mission/control──> mission_node
      └─/speech/say──> speech_node (espeak-ng → USB speaker) ──/speech/speaking──> mutes the mic
```

## Capture (`mic_capture`, Pi)

`arecord` reads the USB receiver as mono S16LE at 48 kHz. A FIR filter downsamples it to 16 kHz, the
rate Whisper expects, and it publishes 100 ms chunks on `/audio` (about 32 KB/s over Wi-Fi), plus
`/audio_level` (RMS) for setting the speech threshold. Check `/audio_level` while talking and while quiet.

## Recognition and parsing (`voice_command_node`, Jetson)

Settings: [`voice_command/config/voice_command.yaml`](../ros2_ws/src/voice_command/config/voice_command.yaml).

1. **Segmenter:** speech starts above −40 dB and ends after 0.8 s of silence (0.3–8 s utterances).
   The mic is ignored while the robot speaks (`/speech/speaking`, plus a short tail), so the robot
   does not hear itself.
2. **Speech-to-text:** whisper.cpp `base.en` on the Jetson GPU, behind a small HTTP adapter
   ([`jetson/inference/whisper_cpp/`](../jetson/inference/whisper_cpp)). We switched from PyTorch
   Whisper because the PyTorch server needed about 1.9 GB of the Jetson's 6.7 GB shared memory
   (mostly the CUDA runtime), which left no room for a local LLM.
3. **Parsing** ([`command_parser.py`](../ros2_ws/src/voice_command/voice_command/command_parser.py)),
   cheapest first:
   - **Keyword:** a bare "stop" is published the moment Whisper hears it, with no LLM and no
     internet.
   - **Rules:** plain color lists ("red, blue, green") and yes/no.
   - **LLM:** everything else goes to an LLM that answers with a JSON command, given the current
     mission context (`/mission/context`) so "skip that one" or "add green after red" resolve
     correctly. The chain is **Gemini 3.5 Flash-Lite, then Groq `gpt-oss-120b`** if Gemini fails, is
     rate-limited or exceeds a 3 s timeout. After a network failure the LLM is skipped for 10 s and
     the robot says "Sorry, I have no connection. Please repeat." Sentences that waited more than
     10 s are dropped instead of being acted on late.
   - `llm_url: http://127.0.0.1:8080` points it at a local llama.cpp server instead (see below).

## Order manager and speech (Pi)

[`order_manager_core.py`](../ros2_ws/src/voice_command/voice_command/order_manager_core.py) (no ROS)
keeps the current order, reads every change back, and waits up to 20 s for "confirm" / "deny".
Stop and resume act at once. It publishes the **full remaining order** (latched), republished after
every house report, and turns mission events into sentences (see [architecture.md](architecture.md)).
At most 6 stops per order, one house per color.

`speech_node` speaks through `espeak-ng` (165 wpm) on the USB speaker. The speaker shares a USB hub
with the mic receiver and **drops off USB above mixer 80% / espeak amplitude 180**.

## Evaluation

Parser test sets: [`voice_command/eval/commands.jsonl`](../ros2_ws/src/voice_command/eval/commands.jsonl)
(typed commands) and the overnight harness in [`jetson/inference/bench2/`](../jetson/inference/bench2)
(synthesized speech with two TTS voices, clean and with added noise, through the whole
audio → Whisper → parser chain).

**Cloud LLMs** ([`jetson/inference/bench2/results/F`](../jetson/inference/bench2/results/F)):

| Model | Typed commands | Spoken commands (audio → parse) | Median LLM latency |
|---|---|---|---|
| Gemini 3.5 Flash-Lite | **69/69** | **263/264** | 1.33 s |
| Groq `openai/gpt-oss-120b` | 68/69 | 254/264 | 0.60 s |
| Groq `qwen/qwen3.8-27b` | 68/69 | 256/264 | 0.58 s |

Gemini made the fewest mistakes, so it comes first; Groq is faster and is the fallback.

**Local LLMs** on the Jetson (llama.cpp, Q4_K_M, CUDA; 58 typed commands; "+rules" means the keyword and
rule paths run first) ([`results/llm`](../results/llm)):

| Model | +rules | LLM only | Mean LLM latency |
|---|---|---|---|
| Qwen3.5-4B | **56/58 (97%)** | 55/58 (95%) | 2.2 s |
| LFM3-1.7B | 48/58 (83%) | 43/58 (74%) | 1.6 s |
| Qwen2.5-1.5B-Instruct | 47/58 (81%) | 44/58 (76%) | 1.1 s |
| Llama-3.2-3B-Instruct | 46/58 (79%) | 43/58 (74%) | 1.5 s |
| Qwen2.5-3B-Instruct | 44/58 (76%) | 42/58 (72%) | 1.5 s |

Qwen3.5-4B is a usable offline fallback, but it is slower, and it only fits in memory next to
whisper.cpp, not next to PyTorch Whisper.

## Tips from use

- Say the whole order in one breath; colors said one at a time become separate new orders.
- Always-on listening means lab chatter can become commands ("yeah, let's do it" → confirm). Keep
  the room quiet during a demo.
- If `mic.log` says "Mic is sending digital silence", the wireless transmitter is off.
