#!/bin/bash
# Builds "Local LLM.app" in the project folder. Needs Xcode or the command line tools.
#   app/build.sh                       the app for this folder, it uses the engine and the models here
#   app/build.sh --release VERSION     the app to give away, with the engine inside (called by release.sh)
set -e; cd "$(dirname "$0")"; ROOT="$(cd .. && pwd)"; T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
V=1.0; ID=local.llm.chat; APP="$ROOT/Local LLM.app"
if [ "$1" = --release ]; then V="$2"; ID=io.github.ashishc-1.big-model-small-mac; APP="$ROOT/release/Local LLM.app"; mkdir -p "$ROOT/release"; fi
xcrun swiftc -O -swift-version 5 -parse-as-library -file-prefix-map "$ROOT=." -target arm64-apple-macosx15.0 Sources/*.swift -o "$T/LocalLLM"
xcrun swiftc icon.swift -o "$T/icon" && "$T/icon" "$T/icon.iconset" && iconutil -c icns "$T/icon.iconset" -o "$T/icon.icns"
C="$T/a/Contents"; mkdir -p "$C/MacOS" "$C/Resources"; cp "$T/LocalLLM" "$C/MacOS/"; cp "$T/icon.icns" "$C/Resources/"
P="$C/Info.plist"; plutil -create xml1 "$P"
s() { plutil -insert "$1" -string "$2" "$P"; }
s CFBundleIdentifier "$ID"; s CFBundleName "Local LLM"; s CFBundleExecutable LocalLLM; s CFBundleIconFile icon; s CFBundlePackageType APPL
s CFBundleShortVersionString "$V"; s CFBundleVersion "$V"; s LSMinimumSystemVersion 15.0; s LSApplicationCategoryType public.app-category.productivity
plutil -insert NSHighResolutionCapable -bool true "$P"; plutil -insert NSAppTransportSecurity -json '{"NSAllowsLocalNetworking":true}' "$P"
if [ "$1" = --release ]; then
  strip -x "$C/MacOS/LocalLLM" 2>/dev/null
  mkdir -p "$C/Frameworks" "$C/Resources/licenses"; cp "$ROOT"/engine/release/llama-server "$ROOT"/engine/release/*.dylib "$C/Frameworks/"
  cp "$ROOT/llm" "$C/Resources/"; cp "$ROOT/LICENSE" "$C/Resources/licenses/Local-LLM-MIT.txt"; cp "$ROOT/licenses/llama.cpp-MIT.txt" "$ROOT/licenses/engine-libraries.txt" "$C/Resources/licenses/"
  for f in "$C"/Frameworks/*; do codesign -f -s - "$f" 2>/dev/null; done
else s LLMRoot "$ROOT"; fi
codesign -f -s - "$T/a" 2>/dev/null; codesign --verify --deep --strict "$T/a"; rm -rf "$APP"; mv "$T/a" "$APP"; echo "built: $APP"
