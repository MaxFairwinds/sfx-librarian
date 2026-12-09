# SFX Library Manager

Local Mac app that indexes SFX libraries, searches them, previews with a waveform, and drags files into Logic. Built from the build outline of Dec 3, 2026; All four milestones are built: find and drag, search by meaning, curate, and spot.

## Layout

- `backend/` — Python (uv). Scanner, SQLite + FTS5 index, local API on `127.0.0.1:47810`.
- `app/` — TypeScript + Vite UI, and the Tauri shell in `app/src-tauri/`.
- `data/` — the index (`index.db`) and a cache of exported regions and converted files. The index and cache are safe to delete; a scan rebuilds them. `chats.db` holds the assistant's saved chats and is not rebuilt. Library audio files are only ever read.

## Everyday use

```sh
cd backend
uv run sfx discover ~/Desktop        # list folders that contain audio
uv run sfx add "/path/to/Library A" "/path/to/Library B"   # one license row per folder
uv run sfx scan                      # index new and changed files; safe to interrupt and re-run
uv run sfx stats
uv run sfx search gravel footsteps slow
uv run sfx serve                     # API + UI at http://127.0.0.1:47810
```

Folders can also be added and scanned from the Libraries dialog in the UI.

## Mac app (needed for dragging into Logic)

Requires Rust. It is installed in `~/.cargo/bin`; add that to `PATH` if `cargo` is not found.

```sh
cd app
npm install
npm run build          # the backend also serves this build in a browser
npm run tauri dev      # development window
npm run tauri build    # SFX Library.app in src-tauri/target/release/bundle/macos
npm run app            # the same build, then installed over /Applications/SFX Library.app and reopened
```

The copy in `/Applications` is a separate copy: after changing the UI or the shell, `npm run app` is what updates it.

Version pins, do not bump one without the others: the drag plugin keeps the `tauri` crate at 2.11.x, so `tauri-macros` is pinned to 2.6.3 in `Cargo.lock` and `@tauri-apps/api` to 2.11 in `package.json`.

The app starts the backend from `backend/.venv` in this checkout and stops it on quit. Set `SFX_BACKEND_DIR` if the checkout moves.

## Setting up on a second Mac

1. Install the tools: [uv](https://docs.astral.sh/uv/), Node.js, Rust (`https://rustup.rs`) and the Xcode command line tools (`xcode-select --install`).
2. Clone this repository, then:

   ```sh
   cd backend && uv sync
   cd ../app && npm install && npm run tauri build
   ```

   Build the app on each Mac: a build only runs on the processor type it was built on, and it looks for the backend in the clone it was built from.
3. The index is not in the repository. Either start fresh (`sfx add`, `sfx scan`), or copy `data/index.db` from the other Mac to keep favorites, collections and license settings, then point it at this Mac's copy of the libraries:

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

## Assistant

The Assistant button (or `A`) opens a chat with Claude on the right. Describe the sound you need; Claude searches the libraries with the same keyword and meaning search as the search box, puts its picks in the main list (click the chip above the list to go back to normal search), and answers with `#123` links that play a sound. It sees what is selected in the list, so "more like this one" works, and it can add sounds to a collection when asked. It can order and filter by the measured properties ("the punchiest", "a drone around 60 Hz"), and find library sounds like any audio file on this Mac (give the path, or it opens a file picker). It has no access to files, the shell or the web: only search, the list, collections, and spotting a video you point it to.

Every chat is saved (in `data/chats.db`, apart from the index). History in the panel lists past chats; open one to read it, bring its picks back into the list, or carry on where it left off. New chat starts a fresh one, and the app reopens on the chat you were last in. The search box above the list finds chats by anything said in them (every word must occur) and opens the chat at the first message that has it; the pencil renames a chat.

Ask it to spot a video ("spot my cut", or paste the file's path) and it runs the spotting described below from the chat: it opens a file picker if you gave no path, shows progress while it works, puts every candidate in a collection named `Spot: <video name>`, and lists the cues with their top candidates. Here the picture is described on your Claude subscription, so no API key is needed; still frames of the video are sent to Anthropic for that. Stop aborts it at the next step, and asking again picks up where it stopped.

The app notes which sounds you listen to for a couple of seconds and which you drag into another program (also in `chats.db`), and Claude can look that up, so "more like the ones I used last week" works and it can tell which of its picks you went with.

It runs through the Claude Agent SDK on your own Claude subscription, using the Claude Code sign-in on this Mac, and counts against that plan's usage limits. On a Mac where Claude Code has never been signed in, do it once:

```sh
cd backend
uv run sfx assistant-login
```

The model is Claude Haiku 5.5; set `SFX_ASSISTANT_MODEL` (for example `claude-sonnet-5-5`) to change it. If `ANTHROPIC_API_KEY` is set in the environment the backend starts in, Claude uses that key and bills it instead of the subscription. This sign-in is for your own use of the app; a copy given to someone else needs their own sign-in or an API key.

## Curating

- **Edit details:** select one or several sounds (⌘-click, ⇧-click) and press `E`. Edits live in the index and are never overwritten by a re-scan.
- **Write into file:** "Save and write into file" in the edit dialog, or from the terminal:

  ```sh
  uv run sfx write-back            # lists what would be written for every edited file; changes nothing
  uv run sfx write-back --apply    # writes it
  ```

  WAV files get the details in iXML (`USER` block, the layout UCS tools read) and the broadcast description; FLAC files get tags. A WAV is rewritten beside the original, its audio is compared byte-for-byte, and only then does it replace the original. Files that cannot be handled safely (RF64, malformed chunks or iXML) are skipped and left untouched. Fields are added or updated, never removed.
- **Licenses:** set license type, commercial use and an access end date per library in the Libraries dialog; one change can be applied to every library from the same vendor. A library whose access end date has passed stops counting as cleared.
- **Usage and audit:** collections double as projects. Dropping a sound into Logic while a project collection is open records the use; so does "Mark as used in…" in the right-click menu, or "Mark all its sounds as used" on the collection. `uv run sfx audit [--project NAME] [--csv]`, or Export CSV in the Libraries dialog, lists every recorded use with its license status, problems first.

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
   - `cue_sheet.csv` and `cue_sheet.json`: every cue with its top candidates (5 by default, `--candidates N`), their library and license status.
   - `markers.mid`: one marker per cue as a MIDI file at 120 bpm. Import it into a Logic project set to 120 bpm, with the project start at the video's first frame. `markers.txt` has the same list as timecode and name.
   - `candidates/`: a copy of each candidate named by the cue's timecode, e.g. `01-00-03-00 C002-1 Door Slam.wav`. Long recordings are cut to an excerpt around the part that matched.
   - `spotting.rpp`: a REAPER project. Open it in REAPER: the video is on the first track, with tracks for ambiences, effects and foley below it and a marker per cue. Each cue is one item at its start time holding all its candidates as takes, the top candidate active; select the item and press `T` to step through the alternates. Ambience items run the length of the cue; effect and foley items show up to 10 seconds of the sound, and dragging the item's edge reveals the rest. The ruler shows the video's timecode. The project refers to the files in `candidates/` by relative path, so move the output folder as a whole. With `--no-files` it refers to the library files directly.
   - `soundcraft/spotting.scraft`: a SoundCraft session with the same layout, written when `soundcraft-cli` is installed (on `PATH`, or its path in `SFX_SOUNDCRAFT_CLI`). The video is on the first track with a marker per cue; each cue's top candidate is on the track's main playlist and the alternates are on the playlists `Alt 2`, `Alt 3`, …, so switch the track's playlist to audition them. SoundCraft keeps its own copies of the sounds in `soundcraft/Audio Files/`. To build the session again from an edited `cue_sheet.json`, run `uv run sfx soundcraft <folder>`; with `--port N` it is built in a running SoundCraft started as `soundcraft --control N` instead, and only when that app's session has no tracks.

Every library is searched, and each candidate is labelled with its license status. `--cleared-only` limits candidates to libraries confirmed for commercial use.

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

`GET /search` (`meaning=` matches a description by sound while `q` supplies the keywords; `sort=`, `pitched=`, `min_pitch=`, `max_pitch=` use the measured properties), `POST /similar-file`, `POST /pick-file`, `GET /suggestions`, `POST /suggestions/apply|undo|reject`, `GET /similar`, `GET /file/{id}`, `GET /file/{id}/audio`, `GET /file/{id}/peaks`, `GET /file/{id}/drag`, `POST /export-region`, `GET|POST /collections`, `PUT|DELETE /collections/{id}/files/{file_id}`, `PATCH /metadata`, `POST /write-back`, `POST /usage`, `GET /audit`, `POST /audit/export`, `PATCH /collections/{id}`, `POST /collections/{id}/mark-used`, `GET /sources`, `PATCH /sources/{id}`, `POST /roots`, `POST /scan`, `GET /status`. Interactive docs at `/api-docs`.

## Notes

- Every library counts as cleared for commercial use, including ones added later; this is set when a library is added and again each time the index is opened. Only a library set to No in the Libraries dialog, or one with a passed access end date, is treated otherwise.
- The identity hash used for duplicates and moved files is the file size plus the first 256 KB, not the whole file.
- ffmpeg is needed for spotting only; a copy comes with the `imageio-ffmpeg` package, and one on `PATH` is used in preference.
- UCS CatIDs in filenames are recognised by their category prefix; subcategory names come from embedded metadata when present.
