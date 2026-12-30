#!/bin/bash
# Builds "Local LLM.app" in the project folder. Needs Xcode or the command line tools.
set -e; cd "$(dirname "$0")"; ROOT="$(cd .. && pwd)"; APP="$ROOT/Local LLM.app"; T="$(mktemp -d)"; trap 'rm -rf "$T"' EXIT
xcrun swiftc -O -swift-version 5 -parse-as-library -target arm64-apple-macosx15.0 Sources/*.swift -o "$T/LocalLLM"
xcrun swiftc icon.swift -o "$T/icon" && "$T/icon" "$T/icon.iconset" && iconutil -c icns "$T/icon.iconset" -o "$T/icon.icns"
mkdir -p "$T/a/Contents/MacOS" "$T/a/Contents/Resources"; cp "$T/LocalLLM" "$T/a/Contents/MacOS/"; cp "$T/icon.icns" "$T/a/Contents/Resources/"
P="$T/a/Contents/Info.plist"; plutil -create xml1 "$P"
s() { plutil -insert "$1" -string "$2" "$P"; }
s CFBundleIdentifier local.llm.chat; s CFBundleName "Local LLM"; s CFBundleExecutable LocalLLM; s CFBundleIconFile icon; s CFBundlePackageType APPL
s CFBundleShortVersionString 1.0; s CFBundleVersion 1; s LSMinimumSystemVersion 15.0; s LLMRoot "$ROOT"; s LSApplicationCategoryType public.app-category.productivity
plutil -insert NSHighResolutionCapable -bool true "$P"; plutil -insert NSAppTransportSecurity -json '{"NSAllowsLocalNetworking":true}' "$P"
codesign -f -s - "$T/a" 2>/dev/null; rm -rf "$APP"; mv "$T/a" "$APP"; echo "built: $APP"
