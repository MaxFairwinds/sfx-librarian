"""The few things the backend asks of the desktop, each done the way macOS, Windows and Linux do it:
showing a file in the file manager, the file picker, and a terminal window for Claude's sign-in."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

MAC = sys.platform == "darwin"
WINDOWS = sys.platform == "win32"
# Keeps console programs started from the windowless backend from flashing a console window on Windows.
QUIET = {"creationflags": 0x08000000} if WINDOWS else {}   # CREATE_NO_WINDOW

FILE_MANAGER = "Finder" if MAC else "Explorer" if WINDOWS else "the file manager"
AUDIO_TYPES = ["wav", "bwf", "aif", "aiff", "flac", "w64", "mp3", "ogg", "m4a", "caf"]
MOVIE_TYPES = ["mov", "mp4", "m4v", "mxf", "avi", "mkv", "webm", "mpg", "mpeg"]
PROMPTS = {"folder": "Choose a folder of sound effects to add as a library",
           "video": "Choose the video to spot",
           "audio": "Choose a sound to match",
           "app": "Choose the SoundCraft program"}


def user() -> str:
    """Who this process runs as, in a form the app's shell can work out for itself too."""
    if WINDOWS:
        return f"{os.environ.get('USERDOMAIN', '')}\\{os.environ.get('USERNAME', '')}".lower()
    return str(os.getuid())


def reveal(path: str) -> None:
    """Open the file manager with this file selected."""
    if MAC:
        subprocess.Popen(["open", "-R", path])
    elif WINDOWS:
        subprocess.Popen(f'explorer /select,"{os.path.normpath(path)}"')   # explorer wants it as one string
    else:
        uri = Path(path).resolve().as_uri()
        asked = None
        if shutil.which("dbus-send"):   # the call most file managers answer by selecting the file
            asked = subprocess.run(
                ["dbus-send", "--session", "--print-reply", "--dest=org.freedesktop.FileManager1",
                 "/org/freedesktop/FileManager1", "org.freedesktop.FileManager1.ShowItems",
                 f"array:string:{uri}", "string:"], capture_output=True, timeout=10).returncode
        if asked != 0:
            subprocess.Popen(["xdg-open", os.path.dirname(path)])   # at least the folder


def _mac_pick(kind: str) -> str | None:
    if kind == "folder":
        choose = f'choose folder with prompt "{PROMPTS[kind]}"'
    else:
        types = ('{"com.apple.application-bundle"}' if kind == "app" else
                 '{"public.movie"}' if kind == "video" else '{"public.audio", "public.movie"}')
        where = ' default location (POSIX file "/Applications")' if kind == "app" else ""
        choose = f'choose file with prompt "{PROMPTS[kind]}" of type {types}{where}'
    script = f'tell application "System Events"\nactivate\nset f to {choose}\nend tell\nreturn POSIX path of f'
    r = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        if "-128" in r.stderr:
            return None
        raise ValueError(f"The file picker could not be opened: {r.stderr.strip()[:200]}")
    return r.stdout.strip()


def _windows_pick(kind: str) -> str | None:
    # An always-on-top window owns the dialog, so it opens in front of the app and not behind it. The owner
    # has to be shown for that to count; it is one invisible dot in the middle of the screen.
    head = ("Add-Type -AssemblyName System.Windows.Forms; [Console]::OutputEncoding = [Text.Encoding]::UTF8; "
            "$top = New-Object System.Windows.Forms.Form -Property @{TopMost = $true; ShowInTaskbar = $false; "
            "FormBorderStyle = 'None'; StartPosition = 'CenterScreen'; Width = 1; Height = 1; Opacity = 0}; "
            "$top.Show(); $top.Activate(); ")
    title = PROMPTS[kind]
    if kind == "folder":
        body = (f"$d = New-Object System.Windows.Forms.FolderBrowserDialog -Property @{{Description = '{title}'}}; "
                "if ($d.ShowDialog($top) -eq 'OK') { $d.SelectedPath }")
    else:
        movies = ";".join(f"*.{t}" for t in MOVIE_TYPES)
        sounds = ";".join(f"*.{t}" for t in AUDIO_TYPES)
        types = ("Programs|*.exe" if kind == "app" else
                 f"Video|{movies}" if kind == "video" else f"Sound or video|{sounds};{movies}")
        body = (f"$d = New-Object System.Windows.Forms.OpenFileDialog -Property @{{Title = '{title}'; "
                f"Filter = '{types}|All files|*.*'}}; if ($d.ShowDialog($top) -eq 'OK') {{ $d.FileName }}")
    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", head + body], capture_output=True,
                       text=True, encoding="utf-8", timeout=600, **QUIET)
    if r.returncode != 0:
        raise ValueError(f"The file picker could not be opened: {r.stderr.strip()[:200]}")
    return r.stdout.strip() or None


def _linux_pick(kind: str) -> str | None:
    title = PROMPTS[kind]
    types = MOVIE_TYPES if kind == "video" else AUDIO_TYPES + MOVIE_TYPES
    patterns = " ".join(f"*.{t} *.{t.upper()}" for t in types)
    if shutil.which("zenity"):
        cmd = ["zenity", "--file-selection", f"--title={title}"]
        cmd += (["--directory"] if kind == "folder" else [] if kind == "app" else
                [f"--file-filter=Sound or video | {patterns}", "--file-filter=All files | *"])
    elif shutil.which("kdialog"):
        cmd = ["kdialog", "--title", title]
        cmd += ["--getexistingdirectory", str(Path.home())] if kind == "folder" else [
            "--getopenfilename", str(Path.home()), f"Sound or video ({patterns})"]
    else:   # the picker that comes with Python itself
        ask = ("askdirectory(title=t)" if kind == "folder" else
               "askopenfilename(title=t, filetypes=[('Sound or video', sys.argv[2]), ('All files', '*')])")
        code = ("import sys, tkinter\nfrom tkinter.filedialog import askdirectory, askopenfilename\n"
                f"root = tkinter.Tk(); root.withdraw(); t = sys.argv[1]\nprint({ask} or '')")
        cmd = [sys.executable, "-c", code, title, patterns]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode not in (0, 1):   # 1 is Cancel
        raise ValueError(f"The file picker could not be opened: {r.stderr.strip()[:200]}")
    return r.stdout.strip() or None


def pick_file(kind: str) -> str | None:
    """Open the system's file picker for a video, an audio file, or a folder of sounds. Blocks until the user
    picks; None if they cancel."""
    kind = kind if kind in PROMPTS else "audio"
    try:
        return _mac_pick(kind) if MAC else _windows_pick(kind) if WINDOWS else _linux_pick(kind)
    except subprocess.TimeoutExpired:
        raise ValueError("Nobody chose a file within ten minutes.")
    except OSError as e:
        raise ValueError(f"The file picker could not be opened: {e}")


def run_in_terminal(folder: Path, name: str, says: str, program: str, args: list[str], after: str) -> None:
    """Open a terminal window that prints `says`, runs the program, then prints `after`. Used for Claude's
    sign-in, which talks to the person in a terminal and opens their browser."""
    folder.mkdir(parents=True, exist_ok=True)
    if WINDOWS:
        script = folder / f"{name}.cmd"
        line = " ".join(f'"{part}"' for part in [program, *args])
        script.write_text(f"@echo off\r\ncd /d \"%USERPROFILE%\"\r\necho {says}\r\necho.\r\n{line}\r\necho.\r\n"
                          f"echo {after}\r\npause\r\n")
        subprocess.Popen(["cmd", "/c", str(script)], creationflags=0x00000010)   # CREATE_NEW_CONSOLE
        return
    quoted = " ".join("'" + part.replace("'", "'\\''") + "'" for part in [program, *args])
    script = folder / (f"{name}.command" if MAC else f"{name}.sh")
    wait = "" if MAC else "printf 'Press Enter to close this window. '; read _\n"   # Terminal.app stays open itself
    script.write_text(f"#!/bin/sh\ncd \"$HOME\"\nclear\necho '{says}'\necho\n{quoted}\necho\necho '{after}'\n{wait}")
    script.chmod(0o755)
    if MAC:
        subprocess.Popen(["open", str(script)])
        return
    for terminal, flag in (("x-terminal-emulator", "-e"), ("gnome-terminal", "--"), ("ptyxis", "--"),
                           ("kgx", "-e"), ("konsole", "-e"), ("xfce4-terminal", "-x"), ("xterm", "-e")):
        if shutil.which(terminal):
            subprocess.Popen([terminal, flag, str(script)])
            return
    raise OSError("No terminal program was found. In a terminal, run: " + quoted)
