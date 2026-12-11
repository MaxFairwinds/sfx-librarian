#!/bin/sh
# Build the downloadable app for Windows or Linux, on that system (the GitHub build runs this; on Windows
# use Git Bash). Like the Mac build in dist.sh, the backend's source and the `uv` program go inside the app,
# and on first launch `uv` downloads Python and the backend's packages into the app's support folder.
#
# Results, in release/:
#   Windows: SFX-Librarian-<version>-windows-x64-setup.exe
#   Linux:   SFX-Librarian-<version>-linux-x86_64.AppImage and SFX-Librarian-<version>-linux-amd64.deb
# The Windows installer is not signed with a Microsoft certificate, so Windows asks whoever downloads it to
# confirm running it (see the README). latest-json.sh then signs these for the app's own updater.
set -e
cd "$(dirname "$0")"

UV_VERSION=0.13.13   # the same as in dist.sh
VERSION=$(sed -n 's/.*"version": *"\([^"]*\)".*/\1/p' src-tauri/tauri.conf.json | head -1)
RES=src-tauri/dist-res
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

case "$(uname -s)" in
  Linux) system=linux; file="uv-x86_64-unknown-linux-gnu.tar.gz" ;;
  MINGW*|MSYS*|CYGWIN*) system=windows; file="uv-x86_64-pc-windows-msvc.zip" ;;
  *) echo "This script builds for Windows and Linux; on a Mac run dist.sh."; exit 1 ;;
esac

# What goes inside the app besides the shell and the UI.
rm -rf "$RES"
mkdir -p "$RES/backend" "$RES/bin"
cp -R ../backend/sfx "$RES/backend/"
find "$RES/backend" -name __pycache__ -type d -prune -exec rm -rf {} +
cp ../backend/pyproject.toml ../backend/uv.lock "$RES/backend/"
url="https://github.com/astral-sh/uv/releases/download/$UV_VERSION/$file"
curl -fsSL -o "$TMP/$file" "$url"
curl -fsSL -o "$TMP/$file.sha256" "$url.sha256"
(cd "$TMP" && sha256sum -c "$file.sha256" >/dev/null)
if [ "$system" = windows ]; then
  # Windows' own tar reads zip files; Git Bash has no unzip.
  "$SYSTEMROOT/System32/tar.exe" -xf "$(cygpath -w "$TMP/$file")" -C "$(cygpath -w "$RES/bin")" uv.exe
else
  tar -xzf "$TMP/$file" -C "$TMP"
  cp "$TMP/uv-x86_64-unknown-linux-gnu/uv" "$RES/bin/uv"
  chmod 755 "$RES/bin/uv"
fi

# sfx_dist switches the shell to the backend inside the app.
RUSTFLAGS="--cfg sfx_dist" npm run tauri build -- --config src-tauri/tauri.dist.conf.json

BUNDLE=src-tauri/target/release/bundle
mkdir -p release
if [ "$system" = windows ]; then
  cp "$BUNDLE"/nsis/*-setup.exe "release/SFX-Librarian-$VERSION-windows-x64-setup.exe"
else
  cp "$BUNDLE"/appimage/*.AppImage "release/SFX-Librarian-$VERSION-linux-x86_64.AppImage"
  cp "$BUNDLE"/deb/*.deb "release/SFX-Librarian-$VERSION-linux-amd64.deb"
fi
ls -l release
