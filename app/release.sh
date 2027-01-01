#!/bin/bash
# Builds the app that people can download: the engine is inside, and the app fetches the model itself. Run ./setup.sh once before.
#   app/release.sh VERSION      writes release/Local-LLM-VERSION.zip
# The engine is built for every Apple Silicon chip (no M2 instructions) and for macOS 15, unlike the one of setup.sh, which fits this Mac.
set -e; cd "$(dirname "$0")/.."; ROOT="$PWD"; TAG=b13810; V="${1:?usage: app/release.sh VERSION}"; OUT="$ROOT/release"
export PATH="$ROOT/engine/venv/bin:$PATH"
stop() { printf '\nStopped: %s\n' "$*" >&2; exit 1; }

WANT=$(shasum -a 256 moe-streaming-metal.patch | cut -c1-16)
if [ "$(cat engine/release/.patch 2>/dev/null)" != "$WANT" ]; then
  B="$ROOT/engine/build-release"; rm -rf "$B" engine/release
  git -c advice.detachedHead=false clone -q --depth 1 -b $TAG https://github.com/ggml-org/llama.cpp "$B"
  (cd "$B" && git apply ../../moe-streaming-metal.patch) || stop "the patch did not apply."
  cmake -S "$B" -B "$B/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=15.0 \
    -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_METAL_EMBED_LIBRARY=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CCACHE=OFF \
    "-DCMAKE_C_FLAGS=-ffile-prefix-map=$B=llama.cpp" "-DCMAKE_CXX_FLAGS=-ffile-prefix-map=$B=llama.cpp" "-DCMAKE_ASM_FLAGS=-ffile-prefix-map=$B=llama.cpp" \
    '-DCMAKE_BUILD_RPATH=@loader_path' -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=@loader_path' > "$B/cmake.log" 2>&1 || stop "cmake failed, see $B/cmake.log"
  cmake --build "$B/build" --target llama-server > "$B/build.log" 2>&1 || stop "the build failed, see $B/build.log"
  mkdir -p engine/release; cp "$B/build/bin/llama-server" engine/release/
  # one real file per library, under the name that the others ask for
  for f in "$B"/build/bin/lib*.dylib; do [ -L "$f" ] && continue; cp "$f" "engine/release/$(otool -D "$f" | tail -1 | xargs basename)"; done
  echo "$WANT" > engine/release/.patch; rm -rf "$B"
fi

# nothing may point outside the app, need a newer macOS, or need a newer chip than the M1
for f in engine/release/llama-server engine/release/*.dylib; do
  otool -L "$f" | tail -n +2 | awk '{print $1}' | grep -vE '^(@rpath/|/usr/lib/|/System/Library/)' && stop "$f needs a library that other Macs do not have."
  for l in $(otool -L "$f" | tail -n +2 | awk '{print $1}' | grep '^@rpath/'); do [ -f "engine/release/${l#@rpath/}" ] || stop "$f needs $l, which is missing."; done
  [ "$(otool -l "$f" | awk '/minos/{print int($2); exit}')" -le 15 ] || stop "$f needs a macOS newer than 15."
  [ "$(otool -tv "$f" | grep -cE '[[:space:]](smmla|ummla|usmmla|bfmmla|bfdot|bfcvtn?|smstart)[[:space:]]')" = 0 ] || stop "$f has instructions that an M1 does not know."
done
if grep -lE "$HOME|/Users/" engine/release/* 2>/dev/null; then stop "these files contain a private path."; fi

app/build.sh --release "$V"
mkdir -p "$OUT"; Z="$OUT/Local-LLM-$V.zip"; rm -f "$Z"
ditto -c -k --keepParent "$OUT/Local LLM.app" "$Z"
echo "packed: $Z, $(($(stat -f %z "$Z")/1000000)) MB, sha256 $(shasum -a 256 "$Z" | cut -d' ' -f1)"
