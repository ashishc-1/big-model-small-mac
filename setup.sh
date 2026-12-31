#!/bin/bash
# Sets everything up on an Apple Silicon Mac: engine, model and app. Safe to run again, finished steps are skipped.
#   ./setup.sh           Mistral 5 Nano, 34 GB build (best answers)
#   ./setup.sh small     the 28 GB build (a little faster, clearly less accurate)
#   ./setup.sh --no-model   engine and app only
# Nothing is installed outside this folder and nothing needs an administrator password.
set -e; cd "$(dirname "$0")"; ROOT="$PWD"; TAG=b13810
say() { printf '\n%s\n' "$*"; }; stop() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

case "${1:-best}" in
  best)  DIR=mistral5-nano-iq2s;   F=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf;;
  small) DIR=mistral5-nano-iq2xxs; F=NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf;;
  --no-model) DIR=;;
  *) stop "usage: ./setup.sh [small|--no-model]";;
esac
case "$DIR" in
  mistral5-nano-iq2s)   SIZE=34051706464;   SHA=b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d;;
  mistral5-nano-iq2xxs) SIZE=28141301344; SHA=b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906;;
esac

say "1/5  Checking this Mac"
[ "$(uname -s)" = Darwin ] || stop "this needs macOS."
[ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = 1 ] || stop "this needs a Mac with Apple Silicon (M1 or newer)."
[ "$(sw_vers -productVersion | cut -d. -f1)" -ge 15 ] || stop "this needs macOS 15 or newer."
RAM=$(($(sysctl -n hw.memsize)/1073741824)); [ $RAM -ge 16 ] || stop "this Mac has $RAM GB of memory, 16 GB is the least that was tested."
xcode-select -p >/dev/null 2>&1 || stop "Apple's command line tools are missing. Install them with:  xcode-select --install   and run this again."
echo "     $(sysctl -n machdep.cpu.brand_string), $RAM GB of memory, macOS $(sw_vers -productVersion)"

if [ -n "$DIR" ] && [ ! -f "models/$DIR/.verified" ]; then
  FREE=$(df -k . | tail -1 | awk '{print int($4/1000000)}'); HAVE=0; [ -f "models/$DIR/$F" ] && HAVE=$(($(du -k "models/$DIR/$F" | cut -f1)/1000000))
  NEED=$((SIZE/1000000000 - HAVE + 12)); [ $FREE -ge $NEED ] || stop "the model needs about $NEED GB of free space, $FREE GB are free."
  echo "     The model is a download of $((SIZE/1000000000)) GB from huggingface.co/ISTA-DASLab, under the Mistral 5 Ecosystem Open-Weight License."
  if [ -t 0 ]; then printf '     Go on? [y/N] '; read -r a; case "$a" in y|Y|yes) ;; *) stop "nothing was downloaded.";; esac; fi
fi

say "2/5  Build tools"
export PATH="$ROOT/engine/venv/bin:$PATH"
if ! command -v cmake >/dev/null || ! command -v ninja >/dev/null; then
  mkdir -p engine; /usr/bin/python3 -m venv engine/venv && engine/venv/bin/pip -q --disable-pip-version-check install cmake ninja || stop "cmake and ninja could not be installed into engine/venv."
fi
echo "     $(cmake --version | head -1), ninja $(ninja --version)"

say "3/5  Engine (llama.cpp $TAG with this project's patch)"
WANT=$(shasum -a 256 moe-streaming-metal.patch | cut -c1-16)
if [ "$(cat engine/app/.patch 2>/dev/null)" != "$WANT" ]; then
  B=engine/build-src
  rm -rf "$B"; git -c advice.detachedHead=false clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp "$B"
  (cd "$B" && git apply ../../moe-streaming-metal.patch) || stop "the patch did not apply."
  cmake -S "$B" -B "$B/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF > "$B/cmake.log" 2>&1 || stop "cmake failed, see $B/cmake.log"
  echo "     compiling, this takes several minutes"
  cmake --build "$B/build" --target llama-server > "$B/build.log" 2>&1 || stop "the build failed, see $B/build.log"
  ENG="$ROOT/$B/build/bin" /usr/bin/python3 tools/install_engine.py; echo "$WANT" > engine/app/.patch; rm -rf "$B"
else echo "     already up to date"; fi

if [ -n "$DIR" ]; then
  say "4/5  Model"
  if [ ! -f "models/$DIR/.verified" ]; then
    mkdir -p "models/$DIR"; echo "$SHA $SIZE $F https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/$F" > "models/$DIR/FILES"
    echo "     downloading, it can be interrupted and continued"; /usr/bin/python3 tools/fetch.py "$ROOT/models/$DIR" || stop "the download did not finish. Run this again to continue."
    echo "     checking the file"; (cd "models/$DIR" && echo "$SHA  $F" | shasum -a 256 -c - >/dev/null) || stop "the file is damaged. Delete models/$DIR/$F and run this again."
    touch "models/$DIR/.verified"
  fi
  echo "     $F is complete"
else say "4/5  Model: skipped"; fi

say "5/5  App"
app/build.sh
say "Done. Open \"Local LLM.app\" in this folder, or run ./llm for the browser version."
