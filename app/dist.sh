#!/bin/sh
# Build the downloadable app: one disk image that runs on Apple silicon and Intel Macs and needs nothing
# installed first. The backend's source and the `uv` program go inside the app; on first launch the app has
# `uv` download Python and the backend's packages into ~/Library/Application Support/SFX Librarian.
#
# The result is release/SFX-Librarian-<version>.dmg, plus the two files the app's own updater reads (see
# update_files below). With a Developer ID Application certificate and a stored
# notarization login it is signed and notarized; without them it is signed ad hoc, and macOS asks the person
# who downloads it to confirm opening it (see the README).
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"

UV_VERSION=0.13.13
APP="SFX Librarian.app"
VERSION=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' src-tauri/tauri.conf.json | head -1)
RES=src-tauri/dist-res
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# What goes inside the app besides the shell and the UI.
rm -rf "$RES"
mkdir -p "$RES/backend" "$RES/bin"
rsync -a --exclude __pycache__ ../backend/sfx "$RES/backend/"
cp ../backend/pyproject.toml ../backend/uv.lock "$RES/backend/"
for arch in aarch64 x86_64; do
  file="uv-$arch-apple-darwin.tar.gz"
  url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$file"
  curl -fsSL -o "$TMP/$file" "$url"
  curl -fsSL -o "$TMP/$file.sha256" "$url.sha256"
  (cd "$TMP" && shasum -a 256 -c "$file.sha256" >/dev/null)
  tar -xzf "$TMP/$file" -C "$TMP"
  cp "$TMP/uv-$arch-apple-darwin/uv" "$RES/bin/uv-$arch"
  chmod 755 "$RES/bin/uv-$arch"
done

rustup target add aarch64-apple-darwin x86_64-apple-darwin
# sfx_dist switches the shell to the backend inside the app; the remap keeps this Mac's folder names out of it.
RUSTFLAGS="--cfg sfx_dist --remap-path-prefix=$HOME=~" npm run tauri build -- --target universal-apple-darwin --config src-tauri/tauri.dist.conf.json

BUILT="src-tauri/target/universal-apple-darwin/release/bundle/macos/$APP"
OUT="release/SFX-Librarian-$VERSION.dmg"
# A Developer ID Application certificate in the keychain is used when there is one (SFX_SIGN_IDENTITY names
# another). Notarizing also needs a login stored once with:
#   xcrun notarytool store-credentials sfx-notary --apple-id <Apple ID> --team-id <team>
# SFX_SIGN_KEYCHAIN names a keychain kept for signing, with its password in SFX_SIGN_KEYCHAIN_PASSWORD_FILE: it
# is unlocked here, so the build can run over SSH, where the login keychain is locked. The notarization login
# is then looked up in that keychain too (store it with the same command plus `--keychain <that keychain>`).
KEYCHAIN_ARG=""
if [ -n "$SFX_SIGN_KEYCHAIN" ]; then
  security unlock-keychain -p "$(cat "$SFX_SIGN_KEYCHAIN_PASSWORD_FILE")" "$SFX_SIGN_KEYCHAIN"
  KEYCHAIN_ARG="--keychain $SFX_SIGN_KEYCHAIN"
fi
IDENTITY=${SFX_SIGN_IDENTITY:-$(security find-identity -v -p codesigning | sed -n 's/.*"\(Developer ID Application: [^"]*\)".*/\1/p' | head -1)}
PROFILE=${SFX_NOTARY_PROFILE:-sfx-notary}

dmg() {   # the disk image: the app beside a shortcut to Applications
  rm -rf "$TMP/dmg" "$OUT"
  mkdir -p release "$TMP/dmg"
  cp -R "$BUILT" "$TMP/dmg/"
  ln -s /Applications "$TMP/dmg/Applications"
  hdiutil create -quiet -volname "SFX Librarian" -srcfolder "$TMP/dmg" -format UDZO "$OUT"
}

# What an installed app updates itself from: the finished app as a .tar.gz, signed with the update key, and
# latest.json, which names the version and where that archive is. Both are uploaded to the GitHub release
# beside the disk image; the app reads <repository>/releases/latest/download/latest.json. The key is not the
# Apple one: it was made once with `npx tauri signer generate --ci -w <file>`, its public half is in
# tauri.conf.json, and an app only accepts updates signed with it, so keep the file safe and out of git.
UPDATE_KEY=${SFX_UPDATE_KEY:-$HOME/sfx-signing/updater.key}
RELEASES=${SFX_RELEASES_URL:-https://github.com/MaxFairwinds/sfx-librarian/releases}
update_files() {
  if [ ! -f "$UPDATE_KEY" ]; then
    echo "No update key at $UPDATE_KEY: the files for in-app updates were not made."
    return
  fi
  archive="SFX-Librarian-$VERSION.app.tar.gz"
  rm -f "release/$archive" "release/$archive.sig" release/latest.json
  mkdir -p release
  COPYFILE_DISABLE=1 tar -czf "release/$archive" -C "$(dirname "$BUILT")" "$APP"
  npx tauri signer sign -f "$UPDATE_KEY" -p "" --app-version "$VERSION" "release/$archive" >/dev/null
  url="$RELEASES/download/v$VERSION/$archive"
  sig=$(cat "release/$archive.sig")
  {
    printf '{\n  "version": "%s",\n  "pub_date": "%s",\n  "platforms": {\n' "$VERSION" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    printf '    "darwin-aarch64": { "url": "%s", "signature": "%s" },\n' "$url" "$sig"
    printf '    "darwin-x86_64": { "url": "%s", "signature": "%s" }\n  }\n}\n' "$url" "$sig"
  } > release/latest.json
  rm "release/$archive.sig"
  echo "Built release/$archive and release/latest.json for in-app updates"
}

if [ -z "$IDENTITY" ]; then
  codesign --force --deep --sign - "$BUILT"
  dmg
  update_files
  echo "Built $OUT ($(du -h "$OUT" | cut -f1)), signed ad hoc: no Developer ID Application certificate was found,"
  echo "so macOS will ask whoever downloads it to confirm opening it."
  exit 0
fi

# Inside out: the programs in Resources first, then the app around them.
for bin in "$BUILT"/Contents/Resources/bin/uv-*; do
  codesign --force --options runtime --timestamp --sign "$IDENTITY" "$bin"
done
codesign --force --options runtime --timestamp --sign "$IDENTITY" "$BUILT"
codesign --verify --deep --strict "$BUILT"

if ! xcrun notarytool history --keychain-profile "$PROFILE" $KEYCHAIN_ARG >/dev/null 2>&1; then
  dmg
  codesign --force --timestamp --sign "$IDENTITY" "$OUT"
  update_files
  echo "Built $OUT, signed as $IDENTITY but NOT notarized: no notarization login named $PROFILE"
  echo "(see the comment in this script). macOS will still ask downloaders to confirm opening it."
  exit 0
fi

# Notarize the app and attach the ticket to it, then the same for the disk image that holds it.
ditto -c -k --keepParent "$BUILT" "$TMP/app.zip"
xcrun notarytool submit "$TMP/app.zip" --keychain-profile "$PROFILE" $KEYCHAIN_ARG --wait
xcrun stapler staple "$BUILT"
update_files
dmg
codesign --force --timestamp --sign "$IDENTITY" "$OUT"
xcrun notarytool submit "$OUT" --keychain-profile "$PROFILE" $KEYCHAIN_ARG --wait
xcrun stapler staple "$OUT"
spctl --assess --type open --context context:primary-signature -v "$OUT" || true
echo "Built $OUT ($(du -h "$OUT" | cut -f1)), signed as $IDENTITY and notarized"
