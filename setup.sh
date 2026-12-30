#!/usr/bin/env bash
# Builds the recognisers into .work/ (git-ignored) at pinned versions. Needs git, cargo, gcc, curl, ffmpeg and uv.
set -euo pipefail
cd "$(dirname "$0")"
TINYASR_REF=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
GIGAAM_REF=e9bbf2e773eedd217c6f0d3b89b9728c41332b7d
PARAKEET_REVISION=7c35754d166cca382ad1e53e68b01e7c575f3a1d
CPU_WHEELS=https://download.pytorch.org/whl/cpu
mkdir -p .work

[ -d .work/tinyasr ] || git clone -q https://github.com/dkaraush/tinyasr .work/tinyasr
git -C .work/tinyasr checkout -q "$TINYASR_REF"
(cd .work/tinyasr && cargo build --release --features c-api)
gunzip -c .work/tinyasr/models/en-ru-uk.tzf.gz > .work/en-ru-uk.tzf
gunzip -c .work/tinyasr/models/silero_vad.onnx.gz > .work/vad.onnx
gcc -O2 -I.work/tinyasr/include -o .work/tinyasr_worker tinyasr_worker.c \
    .work/tinyasr/target/release/libtinyasr.a -lpthread -lm -ldl

uv venv -q --allow-existing -p 3.12 .work/venv
uv pip install -q -p .work/venv/bin/python --index-url "$CPU_WHEELS" torch==2.5.1 torchaudio==2.5.1
uv pip install -q -p .work/venv/bin/python "transformers<5" soundfile numpy \
    "gigaam @ git+https://github.com/salute-developers/GigaAM.git@$GIGAAM_REF"

uv venv -q --allow-existing -p 3.12 .work/parakeet-venv
uv pip install -q -p .work/parakeet-venv/bin/python --index-url "$CPU_WHEELS" torch==2.14.1
uv pip install -q -p .work/parakeet-venv/bin/python "nemo_toolkit[asr]==3.0.0"
model=.work/parakeet-tdt-0.6b-v3.nemo
[ -f "$model" ] || { curl -fsSL -o "$model.part" \
    "https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3/resolve/$PARAKEET_REVISION/$(basename "$model")" \
    && mv "$model.part" "$model"; }

uv venv -q --allow-existing -p 3.12 .work/whisper-venv
uv pip install -q -p .work/whisper-venv/bin/python faster-whisper==1.2.1 "av<17"
while read -r name repo revision; do
    .work/whisper-venv/bin/python -c 'import sys; from huggingface_hub import snapshot_download as get
get(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])' "$repo" "$revision" ".work/whisper-$name"
done <<'MODELS'
small Systran/faster-whisper-small 536b0662742c02347bc0e980a01041f333bce120
large-v3-turbo dropbox-dash/faster-whisper-large-v3-turbo 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf
large-v3 Systran/faster-whisper-large-v3 edaa852ec7e145841d8ffdb056a99866b5f0a478
MODELS
echo "ready: .work/venv/bin/python run.py"
