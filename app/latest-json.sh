#!/bin/sh
# Write release/latest.json, the file an installed app reads to find a newer version, from whatever update
# files are in release/ for this version: the Mac app archive (dist.sh), the Windows installer and the Linux
# AppImage (dist-other.sh, usually run by the GitHub build and downloaded into release/). Each is signed here
# with the update key first; that key stays on this computer and is never given to the GitHub build.
set -e
cd "$(dirname "$0")"
VERSION=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' src-tauri/tauri.conf.json | head -1)
UPDATE_KEY=${SFX_UPDATE_KEY:-$HOME/sfx-signing/updater.key}
RELEASES=${SFX_RELEASES_URL:-https://github.com/MaxFairwinds/sfx-librarian/releases}
if [ ! -f "$UPDATE_KEY" ]; then
  echo "No update key at $UPDATE_KEY: the files for in-app updates were not made."
  exit 0
fi

entries=""
add() {   # add <file name> <platform>...: sign the file if it is there and list it under each platform
  file=$1; shift
  [ -f "release/$file" ] || return 0
  npx tauri signer sign -f "$UPDATE_KEY" -p "" --app-version "$VERSION" "release/$file" >/dev/null
  sig=$(cat "release/$file.sig")
  rm "release/$file.sig"
  for platform in "$@"; do
    [ -z "$entries" ] || entries="$entries,
"
    entries="$entries    \"$platform\": { \"url\": \"$RELEASES/download/v$VERSION/$file\", \"signature\": \"$sig\" }"
  done
  echo "In-app updates: $file ($*)"
}
add "SFX-Librarian-$VERSION.app.tar.gz" darwin-aarch64 darwin-x86_64
add "SFX-Librarian-$VERSION-windows-x64-setup.exe" windows-x86_64
add "SFX-Librarian-$VERSION-linux-x86_64.AppImage" linux-x86_64
if [ -z "$entries" ]; then
  echo "Nothing in release/ for version $VERSION to update from."
  exit 0
fi
printf '{\n  "version": "%s",\n  "pub_date": "%s",\n  "platforms": {\n%s\n  }\n}\n' \
  "$VERSION" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$entries" > release/latest.json
echo "Wrote release/latest.json"
