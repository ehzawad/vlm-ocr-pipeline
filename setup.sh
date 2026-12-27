#!/usr/bin/env bash
# Prepare everything the pipeline needs inside this folder: .venv, vendor/llama.cpp and models/. CPU only, Linux.
# The adapter is gated: accept its license on Hugging Face first, then log in with `hf auth login` or set HF_TOKEN.
# ADAPTER_DIR=/path/to/adapter uses a local copy of the adapter repository instead of downloading it.
set -euo pipefail
cd "$(dirname "$0")"

# Granite Docling V2 support is an open llama.cpp pull request (ggml-org/llama.cpp#33607), not a release: the commit is pinned.
# The vision file below only works with this commit. Later ones expect a different file and return junk with this one.
LLAMA_COMMIT=01d13f420a49f80b6c068eb702efb20bbcfe3f1d
BASE_REPO=MohammadAminDHM/granite-docling-v2-500m-llama.cpp
BASE_REVISION=7f34c7ea62b71daefa4fbbd3551199295ed061de
TEXT=granite-docling-v2-500m-text-Q4_K_M.gguf
VISION=granite-docling-v2-500m-mmproj-f16.gguf
ADAPTER_REPO=ehzawad/granite-docling-v2-500m-bn
ADAPTER_REVISION=683587c7abffec32673709ac0e140d57d98b8e72
ADAPTER_FILES=(adapter_config.json adapter_model.safetensors router.json banglish_lexicon.sha1.txt doclang_repair.py LICENSE NOTICE)

echo "[1/4] Python environment"
if command -v uv >/dev/null; then
  [ -x .venv/bin/python ] || uv venv -q --python 3.12 .venv
  uv pip install -q --python .venv/bin/python -r requirements.txt
else
  [ -x .venv/bin/python ] || "${PYTHON:-python3}" -m venv .venv
  .venv/bin/python -c 'import sys; sys.exit(sys.version_info < (3, 12) and "Python 3.12 or newer is needed (or install uv)")'
  .venv/bin/pip install -q -r requirements.txt
fi

echo "[2/4] llama.cpp ${LLAMA_COMMIT:0:8}"
if [ "$(git -C vendor/llama.cpp rev-parse HEAD 2>/dev/null || true)" != "$LLAMA_COMMIT" ]; then
  mkdir -p vendor/llama.cpp
  git -C vendor/llama.cpp init -q
  git -C vendor/llama.cpp fetch -q --depth 1 https://github.com/ggml-org/llama.cpp "$LLAMA_COMMIT"
  git -C vendor/llama.cpp checkout -q --detach FETCH_HEAD
fi
{
  cmake -S vendor/llama.cpp -B vendor/llama.cpp/build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF \
    -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF &&
  cmake --build vendor/llama.cpp/build --target llama-server -j "${JOBS:-$(nproc)}"
} > vendor/build.log 2>&1 || { tail -n 30 vendor/build.log >&2; echo "The llama.cpp build failed, see vendor/build.log" >&2; exit 1; }

echo "[3/4] models"
mkdir -p models/adapter
.venv/bin/hf download "$BASE_REPO" "$TEXT" "$VISION" --revision "$BASE_REVISION" --local-dir models --quiet >/dev/null
(cd models && sha256sum --check --quiet - <<SUMS
8c16fceb7ecbc41e797ba899e39b10eaffc3a20e3fddbb8dda30195b11313225  $TEXT
45359a72a2a41de459999ff324708696d8dd4d90c71e7fc87ffcfb6c50546bcc  $VISION
SUMS
)
if [ -n "${ADAPTER_DIR:-}" ]; then
  for f in "${ADAPTER_FILES[@]}"; do cp -L "$ADAPTER_DIR/$f" models/adapter/; done
else
  .venv/bin/hf download "$ADAPTER_REPO" "${ADAPTER_FILES[@]}" --revision "$ADAPTER_REVISION" --local-dir models/adapter --quiet >/dev/null || {
    echo "Could not download the adapter. Accept its license at https://huggingface.co/$ADAPTER_REPO, then run: .venv/bin/hf auth login" >&2; exit 1; }
fi

echo "[4/4] adapter to GGUF"
.venv/bin/python convert_adapter.py models/adapter "models/$TEXT" models/bengali-lora-f16.gguf
echo "Ready. Try: .venv/bin/python ocr.py page.png"
