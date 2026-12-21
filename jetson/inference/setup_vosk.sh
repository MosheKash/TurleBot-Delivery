#!/bin/bash
# Install Vosk and download the two English models that fit on the NX.
# (vosk-model-en-us-0.22, the 1.8 GB full model, needs ~6 GB RAM, so it's skipped.)
set -e
cd "$(dirname "$0")"
source venv/bin/activate
pip install vosk
mkdir -p models/vosk
for m in vosk-model-small-en-us-0.15 vosk-model-en-us-0.22-lgraph; do
  [ -d "models/vosk/$m" ] && continue
  wget -nv --tries=5 -O "models/vosk/$m.zip" "https://alphacephei.com/vosk/models/$m.zip"
  python -m zipfile -e "models/vosk/$m.zip" models/vosk/ && rm "models/vosk/$m.zip"
done
# Vosk wants 16 kHz mono 16-bit PCM WAV.
ffmpeg -y -loglevel error -i assets/jfk.flac -ac 1 -ar 16000 -sample_fmt s16 assets/jfk.wav
