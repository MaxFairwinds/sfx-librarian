"""CLAP model wrapper: turns audio windows and text into comparable vectors."""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import soundfile as sf

MODELS = {
    "clap-general": "laion/larger_clap_general",
    "clap-unfused": "laion/clap-htsat-unfused",
}
DEFAULT_MODEL = "clap-general"
SR = 48000          # CLAP's input rate
WINDOW = 10.0       # seconds the model listens to at once
MAX_WINDOWS = 30    # long files are sampled evenly beyond this
SEGMENT_MIN = 30.0  # files longer than this also keep their per-window vectors


def pick_device() -> str:
    import platform

    import torch

    forced = os.environ.get("SFX_DEVICE")
    if forced:
        return forced
    # Apple-silicon GPUs run CLAP well; the GPUs in Intel Macs are slower than the CPU for it.
    if torch.backends.mps.is_available() and platform.machine() == "arm64":
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


class Clap:
    def __init__(self, name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.name = name
        self.device = device or pick_device()
        self._torch = torch
        repo = MODELS[name]
        self.model = ClapModel.from_pretrained(repo).to(self.device).eval()
        proc = ClapProcessor.from_pretrained(repo)
        self.fe, self.tok = proc.feature_extractor, proc.tokenizer

    def _norm(self, t) -> np.ndarray:
        t = self._torch.nn.functional.normalize(t.float(), dim=-1)
        return t.cpu().numpy().astype(np.float32)

    def embed_audio(self, waves: list[np.ndarray]) -> np.ndarray:
        """waves: mono float32 arrays at 48 kHz, each up to WINDOW seconds."""
        inputs = self.fe(waves, sampling_rate=SR, return_tensors="pt")
        with self._torch.inference_mode():
            out = self.model.get_audio_features(**{k: v.to(self.device) for k, v in inputs.items()})
        return self._norm(out)

    def embed_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.tok(texts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        with self._torch.inference_mode():
            out = self.model.get_text_features(**{k: v.to(self.device) for k, v in inputs.items()})
        return self._norm(out)


def _to_model_rate(block: np.ndarray, sr: int) -> np.ndarray:
    mono = block.mean(axis=1) if block.ndim == 2 else block
    if sr != SR:
        import soxr

        mono = soxr.resample(mono, sr, SR, quality="HQ")
    return np.ascontiguousarray(mono, dtype=np.float32)


def load_windows(path: str, start: float | None = None, end: float | None = None) -> list[tuple[float, np.ndarray]]:
    """Cut a file (or the [start, end] part of it) into model-sized windows: [(start_seconds, mono 48 kHz)]."""
    out: list[tuple[float, np.ndarray]] = []
    with sf.SoundFile(path) as f:
        sr = f.samplerate
        a = int((start or 0) * sr)
        b = min(f.frames, int(end * sr)) if end is not None else f.frames
        total = b - a
        if total < sr // 100:  # under 10 ms: nothing to listen to
            return out
        win = int(WINDOW * sr)
        if total <= win:
            starts = [a]
        else:
            n = total // win + (1 if total % win >= 2 * sr else 0)
            starts = [a + i * win for i in range(n)]
            if n > MAX_WINDOWS:
                starts = [a + int(i * (total - win) / (MAX_WINDOWS - 1)) for i in range(MAX_WINDOWS)]
        for s in starts:
            f.seek(s)
            block = f.read(min(win, b - s), dtype="float32", always_2d=True)
            if len(block):
                out.append((s / sr, _to_model_rate(block, sr)))
    return out


def file_vectors(model: Clap, windows: list[tuple[float, np.ndarray]], batch: int = 8):
    """(file_vector, [(start, vector)]) for one file's windows. The file vector is the mean of its windows."""
    vecs = np.concatenate([model.embed_audio([w for _, w in windows[i:i + batch]])
                           for i in range(0, len(windows), batch)])
    mean = vecs.mean(axis=0)
    mean /= np.linalg.norm(mean) + 1e-9
    return mean.astype(np.float32), [(windows[i][0], vecs[i]) for i in range(len(windows))]
