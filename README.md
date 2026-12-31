# SFX Librarian

Local app for macOS, Windows and Linux that indexes your sound effects libraries, searches them by words and by meaning, previews with a waveform, and drags files into your DAW. A built-in Claude assistant finds sounds from a description and can spot a video: it lists what the picture needs and builds a [SoundCraft](https://github.com/storytold/soundcraft) session with library candidates on every cue.

## Download and install

1. Download `SFX-Librarian-<version>.dmg` from the Releases page, open it, and drag SFX Librarian to Applications. One download runs on Apple silicon and Intel Macs.
2. If macOS refuses to open it on a double-click (a build that was not notarized): on macOS 14 and earlier, right-click the app and choose Open. On macOS 15 and later, try to open it, then go to System Settings › Privacy & Security and click Open Anyway.
3. The first launch downloads the search engine (Python and its packages, about 1.5 GB) into `~/Library/Application Support/SFX Librarian`. It takes a few minutes, needs an internet connection, and happens once. The index and the assistant's chats are kept in the same folder; deleting that folder resets the app.
4. Click Libraries (bottom right), then Add a library folder… and pick a folder of sound effects. It is scanned straight away, and keyword search works as soon as the scan finishes. After adding files to a folder later, click Scan for new files.
5. In the same dialog, click Build sound matching to make sounds findable by a description of how they sound. It runs in the background (hours for a large library), can be stopped and continued, and downloads a model of about 800 MB the first time.
6. Click Assistant, then Sign in to Claude (see [Assistant](#assistant)).
7. When a newer version is released, an Update to… button appears at the top of the window. It downloads the new version, checks that it is signed by the same developer, replaces the app and reopens it. Libraries, the index and chats are not touched.

The rest of this page is for working from the source.

## Layout

- `backend/` — Python (uv). Scanner, SQLite + FTS5 index, local API on `127.0.0.1:47810`.
- `backend/tests/` — `uv run python -m unittest discover tests`; needs no library and no model. `backend/tools/train_traits.py` learns `sfx/traits.npz`, what the Sound filter goes by, from an index with sound matching built.
- `app/` — TypeScript + Vite UI, and the Tauri shell in `app/src-tauri/`.
- `data/` — the index (`index.db`) and a cache of exported regions and converted files. The index and cache are safe to delete; a scan rebuilds them. `chats.db` holds the assistant's saved chats and is not rebuilt. Library audio files are only ever read.

## Everyday use

```sh
cd backend
uv run sfx discover ~/Desktop        # list folders that contain audio
uv run sfx add "/path/to/Library A" "/path/to/Library B"   # one library per folder
uv run sfx scan                      # index new and changed files; safe to interrupt and re-run
uv run sfx stats
uv run sfx search gravel footsteps slow
uv run sfx serve                     # API + UI at http://127.0.0.1:47810
```

Folders can also be added and scanned from the Libraries dialog in the UI.

## Mac app (needed for dragging into a DAW)

Requires Rust. It is installed in `~/.cargo/bin`; add that to `PATH` if `cargo` is not found.

```sh
cd app
npm install
npm run build          # the backend also serves this build in a browser
npm run tauri dev      # development window
npm run tauri build    # SFX Librarian.app in src-tauri/target/release/bundle/macos
npm run app            # the same build, then installed over /Applications/SFX Librarian.app and reopened
```

The copy in `/Applications` is a separate copy: after changing the UI or the shell, `npm run app` is what updates it.

Version pins, do not bump one without the others: the drag plugin keeps the `tauri` crate at 2.11.x, so `tauri-macros` is pinned to 2.6.3 in `Cargo.lock` and `@tauri-apps/api` to 2.11 in `package.json`.

The app starts the backend from `backend/.venv` in this checkout and stops it on quit. Set `SFX_BACKEND_DIR` if the checkout moves.

## Building the download

```sh
cd app
sh dist.sh             # release/SFX-Librarian-<version>.dmg
```

This builds the shell for both processor types and puts the backend's source and the `uv` program inside the app, which then installs its own Python environment on first launch (see [Download and install](#download-and-install)). It needs Rust, Node.js and an internet connection. When the keychain holds a Developer ID Application certificate and a notarization login (the script's comments say how to store one), the image is signed and notarized, and opens on a double-click. Otherwise it is signed ad hoc and downloaders get the Open Anyway step.

### Windows and Linux builds

`app/dist-other.sh` builds the Windows installer and the Linux AppImage and `.deb` the same way: the backend's source and `uv` inside the app, Python and the packages downloaded on first launch into `%LOCALAPPDATA%\io.github.maxfairwinds.sfx-librarian` or `~/.local/share/SFX Librarian`. It runs on the system it builds for (Git Bash on Windows). The GitHub build "Build Windows and Linux" runs it for a `v*` tag, or by hand from the Actions page, and keeps the results as downloadable artifacts.

The Windows installer is not signed with a Microsoft certificate. Windows shows "Windows protected your PC" when it is run: click More info, then Run anyway. A PC with Smart App Control turned on refuses it outright.

Not yet tried on real Windows or Linux machines: treat these builds as experimental until they have been.

To release for all three systems: after `dist.sh` on the Mac, download the artifacts of the GitHub build for the same version into `app/release/`, run `sh latest-json.sh` there (it signs each for the in-app updater and lists all of them in `latest.json`), and upload everything in `release/` to the GitHub release.

To release a version: raise `version` in `app/src-tauri/tauri.conf.json` (and `Cargo.toml`, `package.json`), run `dist.sh`, and publish a GitHub release tagged `v<version>` holding the three files from `release/`: the disk image, `SFX-Librarian-<version>.app.tar.gz` and `latest.json`. Installed apps read `latest.json` from the latest published release and offer the update. The archive is signed with the update key (`~/sfx-signing/updater.key` on the build Mac, or `SFX_UPDATE_KEY`); apps accept only updates signed with it, so a lost key means everyone has to download the next version by hand.

## Setting up on a second Mac

1. Install the tools: [uv](https://docs.astral.sh/uv/), Node.js, Rust (`https://rustup.rs`) and the Xcode command line tools (`xcode-select --install`).
2. Clone this repository, then:

   ```sh
   cd backend && uv sync
   cd ../app && npm install && npm run tauri build
   ```

   Build the app on each Mac: a build only runs on the processor type it was built on, and it looks for the backend in the clone it was built from.
3. The index is not in the repository. Either start fresh (`sfx add`, `sfx scan`), or copy `data/index.db` from the other Mac to keep favorites and collections, then point it at this Mac's copy of the libraries:

   ```sh
   cd backend
   uv run sfx roots                                  # shows which library folders are not found here
   uv run sfx relocate /path/to/parent               # matches missing libraries by folder name inside this folder
   uv run sfx relocate "/path/to/Library" --root 3   # or one library at a time
   uv run sfx scan
   ```

   Quit the app on the source Mac before copying `index.db`. Copying an index back the other way needs the same `relocate` step.

## Search

Words are ANDed, the last word matches as a prefix, `"quoted phrases"` stay together, `-word` excludes. If nothing matches every word, results matching any word are shown. Favorites and previously used sounds rank slightly higher. Duplicates and files no longer on disk are hidden.

## Search by meaning (CLAP)

```sh
cd backend
uv run sfx embed              # embed every file that has no vector yet; safe to interrupt and re-run
uv run sfx embed --limit 500  # or a batch at a time
```

Once some files are embedded, the search box matches by words and by meaning together (reciprocal-rank fusion), "More like this" (`S`) finds similar sounds. Each file gets one vector; files over 30 seconds also get one per 10-second window, so a detail inside a long ambience can be found and playback starts at that spot. Favorites are embedded first. Files without a vector still appear through keyword search.

**What is in a sound.** The Sound button in the filter bar narrows the list to sounds with, or without, engines, voices, birds, water, wind or insects in them, and to close or distant, dry or reverberant, indoor or outdoor ones. A name or description that says so is believed; where it says nothing, the vectors are read, for a long recording ten seconds at a time, so an engine in the last half-minute counts. On libraries kept out of the learning the readings find 82 to 97 % of the recordings said to have a thing in them and wrongly flag 9 to 16 % of the others. Distance and place are right about four times in five, and sounds that read as neither are left out of both. Dry or reverberant works on hits and footsteps, less on designed sounds and in the open air.

**The clean part of a recording.** Under the waveform of a sound of 20 seconds or more, "In it" shows which of these things it has and where. Click one, or have it switched off in the Sound filter, and the stretches without it are listed beside it: click one to play it, drag it to take out just that part. A recording of over five minutes is listened to the first time this is asked (10 to 20 seconds on an Intel Mac).

**Groups.** The Group button (or `G`) sorts a search's results into up to nine groups by how they sound, whatever they are called. Play one of each, then open the right group with its number; `0` shows everything again.

Vectors are stored in `index.db`. Run the embed on the fastest Mac (Apple silicon uses the GPU) and copy `index.db` to the other one. The first run downloads the model (about 800 MB) from Hugging Face. Set `SFX_DEVICE=cpu` or `mps` to override the device.

## Measured properties, matching a file, suggested details

```sh
cd backend
uv run sfx analyze                  # measure every sound once; resumable (about 3 files a second on the Intel Mac)
uv run sfx suggest                  # write suggested details for files without them; resumable
uv run sfx suggest --apply name     # or do this from the app's Suggestions window; --undo takes them out again
```

**Measured properties.** `analyze` reads each file once and stores its level (dB, of the audible part), peak, brightness (spectral centroid), pitch (when the sound has one steady pitch, 30 Hz to 5 kHz), how tonal it is, and attack time. `embed` measures them in the same pass, so new libraries need only `embed`. The Sort menu in the filter bar orders the list by them (loudest, quietest, brightest, darkest, lowest or highest pitch, sharpest or slowest attack, shortest, longest); with words in the search box it orders the sounds that have those words. Unmeasured sounds go last. The player shows the figures for the selected sound. They are signal measurements: a chord or a melody has no single pitch and shows none.

**Match a file.** The "Match a file…" button opens a file picker; choose any audio file on this Mac (it need not be in the library; a video works too, its sound track is used) and the list shows the library sounds that sound like it.

**Suggested details.** `suggest` writes a category, description and keywords for files that came without them. Where the file and folder names say what the sound is, Claude (Haiku, on the Claude subscription) reads the names and writes them out; files that differ only in numbers are done as one. Where the name says nothing ("Track 33"), Claude gets the descriptions of the library sounds it resembles and writes a cautious guess, scored by how well the wording fits the audio (0.25 and up is likely right). Sound-alikes are not used to pick categories for named files: across libraries they agree on the category only about a quarter of the time. Suggestions do nothing until applied in the Suggestions window (the button appears when there are some): applying fills only empty fields, shows them in italics, can be undone in one step, and is never written into the audio files. Editing a sound's details confirms them. Only file names, folder names and existing descriptions are sent to Anthropic for this, no audio.

## Layers

Press `T` on a sound (or drag it there, or use the right-click menu) to put it in the Layers tray above the player, up to eight. Play layers (`shift` + `space`) plays them together, each at its own level, while the list goes on playing over them. Sounds of ten seconds or more go round until stopped; shorter ones come once each time the longest starts over, and a tray of only short sounds plays once. Drag all takes every layer out as its own file, Mix to one file writes them at these levels as one 48 kHz, 24-bit WAV to drag out, and Open in SoundCraft makes a new session with a track for each. The tray is kept when the app closes.

## Assistant

The Assistant button (or `A`) opens a chat with Claude on the right. Describe the sound you need; Claude works out what makes it, holds every sound in the libraries against several descriptions of it, whatever the files are called, and puts the best fits in the main list in [groups](#search-by-meaning-clap) by how they sound (click the chip above the list to go back to normal search). What you say about the sound ("no engines", "dry", "far away") goes in as filters. It can also search by words, like the search box. It answers with `#123` links that play a sound. It sees what is selected in the list, so "more like this one" works, and it can add sounds to a collection, find the parts of a long recording without an engine or voices, or put a scene together in the Layers tray when asked. It can order and filter by the measured properties ("the punchiest", "a drone around 60 Hz"), and find library sounds like any audio file on this Mac (give the path, or it opens a file picker). It has no access to files, the shell or the web: only search, the list, collections, and spotting a video you point it to.

Claude cannot hear, so it works from three stand-ins, all computed on your computer:

- **Not like.** Say what the sound must not be ("no whooshes") and sounds named so, or that the matching model finds sound like it, move to the end of the results and are marked. It sorts and never hides: the model catches about half of what it should and marks about one in ten of what it should not.
- **Inside a file.** For one particular sound, Claude opens the front runners and lists each separate sound in them (the takes in a file of many hits) with what the matching model hears it as, out of about ninety kinds (thud, click, whoosh ...), and with measurements: attack, lead-in (how long it is already going before its peak; a swing through the air before a landing shows here), how fast it dies away, where its energy sits, how deep, bright and hard it is as scores out of 100 (so "not too deep, not too thin" is something it can check), and whether a hit ends dry or rings on. It then points at the hit: a link like `#123 at 0:12.40` plays just that hit and drags out as just that part.
- **Not this.** Press X on a sound that is not what you are after (F stars one that is), or just say no in the chat: Claude then marks the ones you mean itself. Claude is told what you marked since its last reply and searches for more like the starred and less like the crossed-out ones; the same search typed again puts a crossed-out sound last and leans away from sounds like it. With three examples of each, the unwanted kind among the first twenty results fell from one in five to one in fourteen in tests on name-labelled sounds; the rest of the list stays in its order. The marks stay on this computer (`uv run sfx judged` lists them).
- **A picture.** Claude can look at a waveform and spectrogram of a sound. The picture is drawn on your computer and sent to Anthropic with the chat; the audio is not. Claude says so the first time it does this in a chat.

These tell kinds of sound apart. They do not tell whether a sound is convincing; that stays with your ears. When you ask for one particular sound without saying how it should sound, Claude asks a few short questions first. From a checkout, `uv run sfx hear <file or sound number> --picture out.png` prints the same list in the terminal.

Every chat is saved (in `data/chats.db`, apart from the index). History in the panel lists past chats; open one to read it, bring its picks back into the list, or carry on where it left off. New chat starts a fresh one, and the app reopens on the chat you were last in. The search box above the list finds chats by anything said in them (every word must occur) and opens the chat at the first message that has it; the pencil renames a chat.

Ask it to spot a video ("spot my cut", or paste the file's path) and it runs the spotting described below from the chat: it opens a file picker if you gave no path, shows progress while it works, puts every candidate in a collection named `Spot: <video name>`, and lists the cues with their top candidates. Here the picture is described on your Claude subscription, so no API key is needed; still frames of the video are sent to Anthropic for that. Stop aborts it at the next step, and asking again picks up where it stopped.

The app notes which sounds you listen to for a couple of seconds and which you drag into another program (also in `chats.db`), and Claude can look that up, so "more like the ones I used last week" works and it can tell which of its picks you went with.

It runs through the Claude Agent SDK on your own Claude subscription and counts against that plan's usage limits. If Claude is not signed in on this Mac, the assistant panel shows a Sign in to Claude button: it opens a Terminal window running Claude Code's own sign-in, which opens your browser. The app never sees your password; the sign-in is kept by Claude Code, and a Mac where Claude Code is already signed in needs no sign-in at all. From a checkout, `uv run sfx assistant-login` in `backend/` does the same.

The model is Claude Sonnet 5.5; set `SFX_ASSISTANT_MODEL` (for example `claude-haiku-5-5`, which is faster and uses less of the subscription) to change it. If `ANTHROPIC_API_KEY` is set in the environment the backend starts in, Claude uses that key and bills it instead of the subscription.

## Curating

- **Edit details:** select one or several sounds (⌘-click, ⇧-click) and press `E`. Edits live in the index and are never overwritten by a re-scan.
- **Write into file:** "Save and write into file" in the edit dialog, or from the terminal:

  ```sh
  uv run sfx write-back            # lists what would be written for every edited file; changes nothing
  uv run sfx write-back --apply    # writes it
  ```

  WAV files get the details in iXML (`USER` block, the layout UCS tools read) and the broadcast description; FLAC files get tags. A WAV is rewritten beside the original, its audio is compared byte-for-byte, and only then does it replace the original. Files that cannot be handled safely (RF64, malformed chunks or iXML) are skipped and left untouched. Fields are added or updated, never removed.
- **Usage:** collections double as projects. Dropping a sound into your DAW while a project collection is open records that it was used there; so does "Mark as used in…" in the right-click menu, or "Mark all its sounds as used" on the collection. Used sounds show the project in their details and rank slightly higher in search.

## Spotting (video to cue sheet)

```sh
cd backend
uv run sfx spot "/path/to/cut.mov" --screenplay script.txt --shot-list shots.txt --start-tc 01:00:00:00
```

What it does, in order:

1. **Shot breakdown:** finds the cuts and saves three frames per shot (more for long shots).
2. **Describe:** sends the frames, and the screenplay and shot list if given, to Claude, which lists what needs sound per shot: ambience, hard effects and foley, each with in and out times, a few keywords and a one-sentence description. This is the only step that sends anything off this Mac. It reaches Claude through the Claude sign-in the in-app assistant uses (your subscription; `uv run sfx assistant-login` if it is not signed in), or through the Anthropic API when `ANTHROPIC_API_KEY` is set; `--describe-with api` or `subscription` forces one. `--shots-only` stops before it and reports how many frames it would send.
3. **Sync hints:** finds abrupt sounds in the video's own audio track and lists the ones that fall inside each effect or foley cue, as likely moments for footsteps and impacts.
4. **Search:** each cue is searched through the local API, keywords by words and the description by meaning, the same search the app runs. Ambiences prefer recordings long enough to cover the cue.
5. **Output**, in `data/spotting/<video name>/` (or `--out`):
   - `cue_sheet.csv` and `cue_sheet.json`: every cue with its top candidates (5 by default, `--candidates N`), and the library each comes from.
   - `markers.mid`: one marker per cue as a MIDI file at 120 bpm. Import it into a Logic project set to 120 bpm, with the project start at the video's first frame. `markers.txt` has the same list as timecode and name.
   - `candidates/`: a copy of each candidate named by the cue's timecode, e.g. `01-00-03-00 C002-1 Door Slam.wav`. Long recordings are cut to an excerpt around the part that matched.
   - `soundcraft/spotting.scraft`: a SoundCraft session. In the app, the **Open in SoundCraft** button under the assistant's spotting reply (or asking it to "open that in SoundCraft") starts SoundCraft, builds the session in it and saves it here; the app finds SoundCraft in the usual install places and asks where it is otherwise. From the command line it is written during spotting when `soundcraft-cli` is installed (on `PATH`, or its path in `SFX_SOUNDCRAFT_CLI`). The video is on the first track with a marker per cue, and tracks for ambiences, effects and foley below it; cues of one kind that overlap go on separate tracks. Ambience clips run the length of the cue; effect and foley clips show up to 10 seconds of the sound. each cue's top candidate is on the track's main playlist and the alternates are on the playlists `Alt 2`, `Alt 3`, …, so switch the track's playlist to audition them. SoundCraft keeps its own copies of the sounds in `soundcraft/Audio Files/`. To build the session again from an edited `cue_sheet.json`, run `uv run sfx soundcraft <folder>`; with `--port N` it is built in a running SoundCraft started as `soundcraft --control N` instead, and only when that app's session has no tracks.

The steps save their results, so a run that stops can be started again with the same command. The cues are in `cues.json` in the output folder: edit them and run again to search the edited list without describing the video again (`--redo` starts over). To skip the describe step entirely, write the cues yourself and pass `--cues FILE`:

```json
[
  {"start": 3.0, "end": 3.6, "kind": "hard_effect", "title": "Door slam",
   "keywords": "door slam", "description": "A wooden door slams shut"}
]
```

`start` (seconds from the first frame) and one of `keywords` or `description` are required; `kind` is `ambience`, `hard_effect` or `foley`.

`--collection NAME` also puts every candidate in a collection of that name, to audition in the app. Timecode is non-drop. The model sees a few stills per shot, so its in and out times are estimates; the sync hints are measured from the audio.

## API

`GET /search` (`meaning=` matches a description by sound while `q` supplies the keywords; `sort=`, `pitched=`, `min_pitch=`, `max_pitch=` use the measured properties; `avoid=` moves sounds named or sounding like something to the end; `like=` and `unlike=` take sound ids and lean the order towards and away from them), `POST /similar-file`, `POST /inside`, `GET|POST /judged`, `POST /pick-file`, `GET /suggestions`, `POST /suggestions/apply|undo|reject`, `GET /similar`, `GET /file/{id}`, `GET /file/{id}/audio`, `GET /file/{id}/peaks`, `GET /file/{id}/drag`, `POST /export-region`, `GET|POST /collections`, `PUT|DELETE /collections/{id}/files/{file_id}`, `PATCH /metadata`, `POST /write-back`, `POST /usage`, `PATCH /collections/{id}`, `POST /collections/{id}/mark-used`, `GET /sources`, `PATCH /sources/{id}`, `POST /roots`, `POST /scan`, `GET /status`. Interactive docs at `/api-docs`.

## Notes

- The identity hash used for duplicates and moved files is the file size plus the first 256 KB, not the whole file.
- ffmpeg is needed for spotting only; a copy comes with the `imageio-ffmpeg` package, and one on `PATH` is used in preference.
- UCS CatIDs in filenames are recognised by their category prefix; subcategory names come from embedded metadata when present.

## License

MIT; see [LICENSE](LICENSE).

The depth, brightness and hardness scores in [backend/sfx/timbre.py](backend/sfx/timbre.py) are ported from the AudioCommons [timbral models](https://github.com/AudioCommons/timbral_models) (Copyright 2018 Andy Pearce, Institute of Sound Recording, University of Surrey), which are under the Apache License 2.0; a copy is in [backend/sfx/licenses/Apache-2.0.txt](backend/sfx/licenses/Apache-2.0.txt), and the file says what was changed.
