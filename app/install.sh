#!/bin/sh
# Build the Mac app and put it in /Applications, replacing the copy there. Quits the app first if it is open
# and opens the new one afterwards.
set -e
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
APP="SFX Librarian.app"

npm run tauri build

if pgrep -qf "/Applications/$APP/"; then
  osascript -e 'tell application "SFX Librarian" to quit' || true
  for _ in 1 2 3 4 5 6 7 8 9 10; do pgrep -qf "/Applications/$APP/" || break; sleep 1; done
fi
rsync -a --delete "src-tauri/target/release/bundle/macos/$APP/" "/Applications/$APP/"
open "/Applications/$APP"
echo "Installed /Applications/$APP"
