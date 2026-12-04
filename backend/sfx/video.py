"""Reading the reference video for spotting: properties, cuts, still frames, and onsets in its audio track."""
from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np

SIG_W, SIG_H = 32, 18   # frames are compared at this size to find cuts


def ffmpeg() -> str:
    """ffmpeg from PATH when installed, otherwise the copy that ships with the imageio-ffmpeg package."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


@dataclass
class VideoInfo:
    duration: float
    fps: float
    width: int
    height: int
    has_audio: bool
    timecode: str | None   # start timecode stored in the file, if any


def probe(path: str) -> VideoInfo:
    err = subprocess.run([ffmpeg(), "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr
    video = re.search(r"Stream #.*Video:.*", err)
    if not video:
        raise ValueError(f"no video stream found in {path}")
    line = video.group(0)
    size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line)
    fps = re.search(r"([\d.]+) fps", line) or re.search(r"([\d.]+) tbr", line)
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err)
    if not (size and fps and dur):
        raise ValueError(f"could not read the size, frame rate or duration of {path}")
    tc = re.search(r"timecode\s*:\s*(\d\d:\d\d:\d\d[:;]\d\d)", err)
    return VideoInfo(
        duration=int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)),
        fps=float(fps.group(1)), width=int(size.group(1)), height=int(size.group(2)),
        has_audio=bool(re.search(r"Stream #.*Audio:", err)), timecode=tc.group(1) if tc else None)


def frame_changes(path: str, fps: float, progress=None) -> np.ndarray:
    """How much the picture changes from each frame to the next (0-255 mean absolute difference of a
    32x18 thumbnail). Entry i compares frame i with frame i-1; entry 0 is 0."""
    size = SIG_W * SIG_H * 3
    proc = subprocess.Popen(
        [ffmpeg(), "-v", "error", "-i", path, "-an", "-vf", f"fps={fps},scale={SIG_W}:{SIG_H}",
         "-pix_fmt", "rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    out, prev, n = [], None, 0
    while True:
        buf = proc.stdout.read(size)
        if len(buf) < size:
            break
        frame = np.frombuffer(buf, dtype=np.uint8).astype(np.int16)
        out.append(0.0 if prev is None else float(np.abs(frame - prev).mean()))
        prev = frame
        n += 1
        if progress and n % 500 == 0:
            progress(n)
    proc.wait()
    return np.asarray(out, dtype=np.float32)


def find_cuts(changes: np.ndarray, fps: float, threshold: float = 22.0, min_shot: float = 0.4) -> list[int]:
    """Frame numbers where a new shot starts. A cut is a frame-to-frame change that is large in
    absolute terms and also stands well above the motion around it (so fast action is not cut up)."""
    cuts, last, gap = [], 0, max(1, int(round(min_shot * fps)))
    half = max(2, int(round(fps / 2)))
    for i in np.flatnonzero(changes > threshold):
        i = int(i)
        if i - last < gap:
            continue
        around = np.concatenate([changes[max(1, i - half):i], changes[i + 1:i + 1 + half]])
        if len(around) and changes[i] < 3.0 * float(np.median(around)) + 4.0:
            continue
        cuts.append(i)
        last = i
    return cuts


def shots_from_cuts(cuts: list[int], n_frames: int, fps: float) -> list[dict]:
    edges = [0] + cuts + [n_frames]
    return [{"shot": k + 1, "start": round(a / fps, 3), "end": round(b / fps, 3)}
            for k, (a, b) in enumerate(zip(edges, edges[1:])) if b > a]


def frame_times(start: float, end: float, per_shot: int, every: float, max_frames: int) -> list[float]:
    """Evenly spaced moments inside a shot: at least `per_shot`, one more per `every` seconds, up to `max_frames`."""
    length = end - start
    n = max(1, min(max_frames, max(per_shot, int(length // every) + 1)))
    if length < 0.5:
        n = 1
    return [round(start + length * (k + 0.5) / n, 3) for k in range(n)]


def save_frame(path: str, t: float, out: str, width: int = 768) -> bool:
    r = subprocess.run([ffmpeg(), "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", path, "-frames:v", "1",
                        "-vf", f"scale='min({width},iw)':-2", "-q:v", "4", out], capture_output=True)
    return r.returncode == 0


def read_audio(path: str, sample_rate: int = 22050) -> np.ndarray:
    r = subprocess.run([ffmpeg(), "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(sample_rate),
                        "-f", "f32le", "-"], capture_output=True)
    return np.frombuffer(r.stdout[:len(r.stdout) // 4 * 4], dtype=np.float32)


def onsets(x: np.ndarray, sample_rate: int = 22050, hop: int = 256, win: int = 1024,
           sensitivity: float = 1.5, min_gap: float = 0.08) -> list[tuple[float, float]]:
    """Moments where sound starts abruptly (footsteps, impacts), as (seconds, strength 0-1).
    Spectral flux: the summed rise in level across frequency bands from one short slice to the next,
    kept where it is a local peak standing above the surrounding half second."""
    if len(x) < win * 2:
        return []
    window = np.hanning(win).astype(np.float32)
    n = 1 + (len(x) - win) // hop
    flux = np.zeros(n, dtype=np.float32)
    prev = None
    step = 4096   # slices per block, to bound memory on long films
    for a in range(0, n, step):
        b = min(n, a + step)
        idx = np.arange(a, b)[:, None] * hop + np.arange(win)[None, :]
        mag = np.log1p(50.0 * np.abs(np.fft.rfft(x[idx] * window, axis=1)))
        first = mag[:1] if prev is None else prev
        diff = np.diff(np.concatenate([first, mag]), axis=0)
        flux[a:b] = np.maximum(diff, 0.0).sum(axis=1)
        prev = mag[-1:]
    top = float(flux.max())
    if top <= 0:
        return []
    flux /= top
    rate = sample_rate / hop
    half, gap = max(1, int(rate * 0.25)), max(1, int(rate * min_gap))
    out, last = [], -gap
    for i in range(1, n - 1):
        if flux[i] < 0.05 or flux[i] < flux[i - 1] or flux[i] < flux[i + 1] or i - last < gap:
            continue
        local = flux[max(0, i - half):i + half]
        if flux[i] >= sensitivity * float(np.mean(local)) + 0.02 and flux[i] >= float(local.max()) * 0.999:
            out.append((round((i * hop + win / 2) / sample_rate, 3), round(float(flux[i]), 3)))
            last = i
    return out


# --- timecode -------------------------------------------------------------------

def parse_timecode(tc: str, fps: float) -> int:
    """HH:MM:SS:FF to a frame count (non-drop)."""
    parts = re.split(r"[:;]", tc.strip())
    if len(parts) != 4 or not all(p.isdigit() for p in parts):
        raise ValueError(f"timecode must look like 01:00:00:00, got {tc!r}")
    h, m, s, f = map(int, parts)
    return ((h * 60 + m) * 60 + s) * int(round(fps)) + f


def timecode(seconds: float, fps: float, start_frames: int = 0) -> str:
    """Seconds from the start of the video to HH:MM:SS:FF. Non-drop: frames are counted at the
    nominal rate (24 for 23.976, 30 for 29.97), which is how film and most post work runs."""
    base = int(round(fps))
    total = int(round(seconds * fps)) + start_frames
    f = total % base
    s = total // base
    return f"{s // 3600:02d}:{s // 60 % 60:02d}:{s % 60:02d}:{f:02d}"


# --- markers --------------------------------------------------------------------

def _varlen(n: int) -> bytes:
    out = [n & 0x7F]
    while n > 0x7F:
        n >>= 7
        out.append((n & 0x7F) | 0x80)
    return bytes(reversed(out))


def marker_midi(markers: list[tuple[float, str]], end: float) -> bytes:
    """A Standard MIDI File holding only markers. Tempo is 120 bpm, so one second is exactly two beats."""
    ppq = 480
    per_second = ppq * 2
    track = b"\x00\xff\x51\x03\x07\xa1\x20"   # tempo: 500000 microseconds per quarter note
    at = 0
    for t, text in sorted(markers):
        tick = int(round(max(0.0, t) * per_second))
        data = text.encode("ascii", "replace")[:120]
        track += _varlen(tick - at) + b"\xff\x06" + _varlen(len(data)) + data
        at = tick
    track += _varlen(max(0, int(round(end * per_second)) - at)) + b"\xff\x2f\x00"
    return (b"MThd" + (6).to_bytes(4, "big") + (0).to_bytes(2, "big") + (1).to_bytes(2, "big") + ppq.to_bytes(2, "big")
            + b"MTrk" + len(track).to_bytes(4, "big") + track)
