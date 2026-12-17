"""How deep, how bright and how hard a sound is, as numbers on the scales of the AudioCommons timbral models.

Ported from `timbral_depth`, `timbral_brightness` and `timbral_hardness` of timbral_models 0.4
(https://github.com/AudioCommons/timbral_models), Copyright 2018 Andy Pearce, Institute of Sound Recording,
University of Surrey, UK, licensed under the Apache License, Version 2.0 (licenses/Apache-2.0.txt beside this file). Changed
here: rewritten on numpy alone; a sound is taken as one event, so nothing detects onsets; the input is one sound
at 48 kHz, not a file. Depth and brightness keep the original's weights. Hardness does not: of the original's six
ingredients it keeps the three that carry it (the widest band the attack fills, where the attack's spectrum
balances, the attack time), replaces the Zwicker loudness of the midband with a plain level, and leaves out the
two that need a harmonic/percussive separation; the weights were then fitted again to the original's own answers.

The models were fitted to listeners' ratings of whole clips: about 0 is not deep / bright / hard at all, about 100
is as deep / bright / hard as sounds get, and a value can run a little past either end. In their makers' listening
tests depth followed the ratings at r = 0.93, brightness at r = 0.81, hardness at r = 0.75. Against the original
on 701 single hits from a sound-effects library: brightness is the same number, depth follows at r = 0.995 (97 in
100 within 2 points), hardness at r = 0.98 on hits the weights were not fitted to (94 in 100 within 5 points).
"""
from __future__ import annotations

import numpy as np

RATE = 48000   # what the sound is brought to before it is measured: the models' spectra are not rate-independent


def _spectra(x: np.ndarray, size: int, whole_when_equal: bool) -> tuple[np.ndarray, np.ndarray]:
    """Power spectra of Hamming-windowed frames, three quarters overlapping, each with its mean removed
    (frames x bins), and the frequency of each bin. A sound shorter than one frame is one frame, zero-padded."""
    if len(x) > size or (whole_when_equal and len(x) == size):
        frames = np.lib.stride_tricks.sliding_window_view(x, size)[::size // 4]
    else:
        frames = x[None, :]
    n = frames.shape[1]
    win = np.hamming(n + 1)[:-1]
    spec = np.abs(np.fft.rfft((frames - frames.mean(axis=1, keepdims=True)) * win, size, axis=1)) ** 2 / win.sum() ** 2
    spec[:, 1:-1] *= 2
    return spec, np.fft.rfftfreq(size, 1 / RATE)


def _filtered(x: np.ndarray, *bands: tuple[str, float]) -> list[np.ndarray]:
    """`x` after a 20 Hz high-pass, and that again after each of `bands` ("low" or "high", cutoff in Hz): every
    filter is three second-order Butterworth filters in a row, as in the models, applied through their response
    at each frequency (the same samples come out as from running the filters over the sound). Filtering the
    samples before the spectra are taken matters: done on the spectra instead, what the window smears up from a
    strong low end would count as highs."""
    n = len(x) + RATE // 2                      # room for the filters to ring out, cut off again below
    size = 1 << (n - 1).bit_length()
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(size))

    def response(kind: str, cutoff: float) -> np.ndarray:
        k = np.tan(np.pi * cutoff / RATE)
        norm = 1 / (1 + np.sqrt(2) * k + k * k)
        top = k * k * (1 + 2 * z + z * z) if kind == "low" else 1 - 2 * z + z * z
        return (norm * top / (1 + 2 * (k * k - 1) * norm * z + (1 - np.sqrt(2) * k + k * k) * norm * z * z)) ** 3

    base = np.fft.rfft(x, size) * response("high", 20.0)
    return [np.fft.irfft(base * g, size)[:len(x)] for g in [1.0] + [response(k, c) for k, c in bands]]


def _peaks(a: np.ndarray, freq: np.ndarray, by: float) -> list[float]:
    """Frequencies of the peaks of a spectrum scaled 0 to 1 that stand at least `by` above the dips beside them
    (the peak picking of the MIRtoolbox, as the timbral models use it), each placed between bins by a parabola."""
    ext = np.concatenate([[-2.0], a, [-2.0]])
    fx = np.concatenate([[-1.0], freq, [-1.0]])
    d = np.diff(ext)
    mx = np.flatnonzero((a >= by) & (d[:-1] > 0) & (d[1:] <= 0)) + 1
    if not len(mx):
        return []
    final = []
    j = 0
    bufmin, bufmax = 2.0, ext[mx[0]]
    oldmin = ext[:mx[0] - 1].min() if mx[0] > 1 else ext[0]
    for jj in range(1, len(mx)):
        between = ext[mx[jj - 1]] if mx[jj - 1] + 1 == mx[jj] - 1 else ext[mx[jj - 1]:mx[jj] - 1].min()
        bufmin = min(bufmin, between)
        if bufmax - bufmin < by:
            if ext[mx[jj]] > bufmax:
                j, bufmax = jj, ext[mx[jj]]
                oldmin, bufmin = min(oldmin, bufmin), 2.0
            else:
                oldmin = min(oldmin, bufmin)
        else:
            if bufmax - oldmin < by:
                oldmin = min(oldmin, bufmin)
            else:
                final.append(mx[j])
                oldmin = bufmin
            j, bufmax, bufmin = jj, ext[mx[jj]], 2.0
    if bufmax - oldmin >= by and bufmax - ext[mx[j] + 1:].min() >= by:
        final.append(mx[j])
    out = []
    for i in final:
        if 1 < i < len(ext) - 2:
            y0, ym, yp = ext[i], ext[i - 1], ext[i + 1]
            p = (yp - ym) / (2 * (2 * y0 - yp - ym))
            out.append((1 - p) * fx[i] + p * fx[i + 1] if p >= 0 else (1 + p) * fx[i] - p * fx[i - 1])
        else:
            out.append(fx[i])
    return out


def depth(x: np.ndarray) -> float | None:
    """How deep one sound is (mono, at RATE). None when it cannot be said (silence, no spectral peak)."""
    x = np.asarray(x, dtype=np.float64)
    top = np.abs(x - x.mean()).max() if len(x) else 0.0
    if len(x) < 64 or top < 1e-9:
        return None
    x, x2k, x500 = _filtered(x, ("low", 2000.0), ("low", 500.0))
    top = np.abs(x).max()
    if top < 1e-9:
        return None
    x, x2k, x500 = x / top, x2k / top, x500 / top
    spec, freq = _spectra(x, 4096, False)
    low2k, low500 = _spectra(x2k, 4096, False)[0], _spectra(x500, 4096, False)[0]
    power = spec.sum(axis=1)
    if power.sum() <= 0:
        return None
    # A frame counts when it holds more than a thousandth of full power. The original leaves a sound without such
    # a frame (a short, peaky hit) with no low end at all; here its loudest frame always counts.
    loud = power > 10 ** (-60 / 20)
    loud[int(power.argmax())] = True
    centre = np.where(loud, (low2k * freq).sum(axis=1) / np.maximum(low2k.sum(axis=1), 1e-30), 0.0)
    m1 = min(float(np.average(centre, weights=power)), 2000.0)       # where the part below 2 kHz balances
    m2 = float(np.average(np.where(loud, low500.sum(axis=1) / np.maximum(power, 1e-30), 0.0), weights=power))
    # How long it lasts: from the loudest 256 samples until 40 dB under them.
    n = (len(x) - 1) // 256
    rms = np.sqrt(np.concatenate([(x[:n * 256].reshape(n, 256) ** 2).mean(axis=1), [(x[n * 256:] ** 2).mean()]]))
    rms = rms / rms.max()
    after = rms[int(rms.argmax()):]
    under = np.flatnonzero(after < 0.01)
    lasts = (under[0] if len(under) else len(after)) * 256 / RATE
    if lasts <= 0:
        return None
    m3 = float(np.log10(lasts))
    whole = spec.sum(axis=0)
    span = whole.max() - whole.min()
    # The lowest peak of the whole spectrum, taken as a pitch. Peaks under 20 Hz are left out: the original lets a
    # peak in the lowest bin through, and its logarithm then sends the result to infinity.
    found = [f for f in _peaks((whole - whole.min()) / span, freq, 0.01) if f >= 20.0] if span > 0 else []
    if not found:
        return None
    m4 = float(np.log10(min(found)))
    sig = m2 ** 10 / (m2 ** 10 + 0.2)
    return float(np.dot([m1, m2, m3, m4, m2 * m3, sig * m3, 1.0],
                        [-0.0043703565847874465, 32.83743202462131, 4.750862716905235, -14.217438690256062,
                         3.8782339862813924, -0.8544826091735516, 66.69534393444391]))


def brightness(x: np.ndarray) -> float | None:
    """How bright one sound is (mono, at RATE). None for silence."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 64 or np.abs(x - x.mean()).max() < 1e-9:
        return None
    x, x2k, x100 = _filtered(x, ("high", 2000.0), ("high", 100.0))
    spec, freq = _spectra(x, 2048, True)
    power = spec.sum(axis=1)
    high = _spectra(x2k, 2048, True)[0].sum(axis=1)
    mid = _spectra(x100, 2048, True)[0]
    midpower = mid.sum(axis=1)
    ok, okmid = power > 0, midpower > 0
    if not ok.any() or not okmid.any() or high[ok].sum() <= 0:
        return None
    ratio = float(np.average(high[ok] / power[ok], weights=power[ok]))
    centre = float(np.average((mid[okmid] * freq).sum(axis=1) / midpower[okmid], weights=midpower[okmid]))
    return 4.613128018020465 * float(np.log10(ratio)) + 17.378889309312974 * float(np.log10(centre)) + 17.434733750553022


def _at_minus_24(x: np.ndarray) -> np.ndarray:
    """`x` brought to a loudness of -24 LUFS (ITU-R BS.1770, as pyloudnorm measures it), or to full scale when
    that would clip: the level the hardness model's absolute thresholds expect."""
    y = np.concatenate([x, np.zeros(max(0, int(0.4 * RATE) - len(x)))])
    size = 1 << (len(y) + RATE // 4 - 1).bit_length()
    z = np.exp(-2j * np.pi * np.fft.rfftfreq(size))
    a = 10 ** (4.0 / 40)                                    # the K weighting: a 4 dB shelf above 1.5 kHz ...
    w = 2 * np.pi * 1500.0 / RATE
    al, c, r = np.sin(w) / np.sqrt(2), np.cos(w), 2 * np.sqrt(a)
    shelf = (a * ((a + 1) + (a - 1) * c + r * al) - 2 * a * ((a - 1) + (a + 1) * c) * z + a * ((a + 1) + (a - 1) * c - r * al) * z * z) \
        / (((a + 1) - (a - 1) * c + r * al) + 2 * ((a - 1) - (a + 1) * c) * z + ((a + 1) - (a - 1) * c - r * al) * z * z)
    w = 2 * np.pi * 38.0 / RATE                             # ... and a high-pass at 38 Hz
    al, c = np.sin(w), np.cos(w)
    high = ((1 + c) / 2 * (1 - 2 * z + z * z)) / ((1 + al) - 2 * c * z + (1 - al) * z * z)
    k = np.fft.irfft(np.fft.rfft(y, size) * shelf * high, size)[:len(y)]
    block, step = int(0.4 * RATE), int(0.1 * RATE)
    count = int(np.round((len(y) / RATE - 0.4) / 0.1)) + 1
    power = np.array([np.sum(k[j * step:j * step + block] ** 2) / block for j in range(count)])
    with np.errstate(divide="ignore"):
        loud = -0.691 + 10 * np.log10(power)
        kept = power[loud >= -70.0]
        if len(kept):
            kept = power[(loud >= -70.0) & (loud >= -0.691 + 10 * np.log10(kept.mean()) - 10.0)]
        level = -0.691 + 10 * np.log10(kept.mean()) if len(kept) else -np.inf
    out = x * 10 ** ((-24.0 - level) / 20) if np.isfinite(level) else x.copy()
    top = np.abs(out).max()
    return out / top if top > 1.0 or not np.isfinite(level) else out


def _envelope(x: np.ndarray) -> np.ndarray:
    """The level of a sound as the models follow it: each peak is held for 10 ms and then let fall, in a straight
    line, at a rate that would take 100 ms from the highest peak down to nothing."""
    mag = np.abs(x)
    fall, hold = mag.max() / (0.1 * RATE), 0.01 * RATE
    out, last, held = np.empty(len(mag)), 0.0, 0
    for i, v in enumerate(mag.tolist()):
        if v >= last:
            last, held = v, 0
        elif held < hold:
            held += 1
        else:
            last = max(last - fall, v)
        out[i] = last
    return out


def _attack(env: np.ndarray, rate: float, fixed: bool) -> tuple[float, int] | None:
    """The rise of a level curve up to its highest point, as the models time it: (seconds, where it starts).
    `fixed`: from 20% to 90% of the way up; otherwise by the 'minimum effort' rule of the CUIDADO project."""
    env = env / env.max()
    top = int(env.argmax())
    if top == 0:
        return None
    low = int(np.flatnonzero(env[:top] == env[:top].min())[-1])
    seg = env[low:top + 1]
    span = seg.max() - seg.min()
    if fixed:
        a = int(np.argmax(seg >= 0.2 * span + seg.min()))
        b = a + int(np.argmax(seg[a:] >= 0.9 * span + seg.min()))
    else:
        at = np.array([int(np.argmax(seg >= t)) for t in np.linspace(0.1, 0.9, 9) * span + seg.min()], dtype=float)
        effort = np.diff(at)
        limit = effort.mean() * 3
        first = int(np.argmax(effort <= limit))
        rest = effort[first:]
        last = int(np.argmax(rest >= limit)) or len(rest) - 1
        a, b = at[first], at[last + first]
        if a == b:
            a, b = at[0], at[-1]
    return min(1.0 / rate if a == b else (b - a + 1.0) / rate, (int(rate * 0.1) + 1.0) / rate), int(a) + low


def _hard_parts(x: np.ndarray) -> tuple[float, float, float, float] | None:
    """What the hardness of one sound (mono, at RATE) is worked out from: log10 of the widest band it fills during
    its attack, log10 of where the spectrum of the 125 ms from the start of its attack balances, log10 of its
    attack time in seconds, and log10 of its level between 770 Hz and 2.3 kHz."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 64 or np.abs(x).max() < 1e-9:
        return None
    x = np.concatenate([np.zeros(4097), _at_minus_24(x)])
    rise = _attack(_envelope(x), RATE, False)
    if rise is None:
        return None
    # The band it fills, every 128 samples: from where 5% of the frame's level has been passed going up, to the
    # highest frequency still above -75 dB.
    frames = np.lib.stride_tricks.sliding_window_view(x, 4096)[::128]
    mag = np.abs(np.fft.rfft(frames - frames.mean(axis=1, keepdims=True), axis=1)) / np.sqrt(RATE * 4096.0)
    freq = np.fft.rfftfreq(4096, 1 / RATE)
    level = mag.sum(axis=1)
    counts = level > 0.1 * (level.max() - level.min()) + level.min()
    on = np.argmax(np.cumsum(mag, axis=1) >= 0.05 * level[:, None], axis=1)
    above = mag >= 10 ** (-75 / 20)
    off = mag.shape[1] - 1 - np.argmax(above[:, ::-1], axis=1)
    band = np.where(counts & above.any(axis=1), freq[off] - freq[on], 0.0)
    widest = None
    if band.max() > 0:
        start = _attack(band.copy(), RATE / 128.0, True)
        if start is not None:
            tail_ = band[start[1]:]
            widest = float(tail_[:37].max() if len(tail_) > start[1] + 37 else tail_.max())
    if widest is None or widest <= 512.0:
        widest = RATE / 512.0
    seg = x[rise[1]:rise[1] + int(0.125 * RATE)]
    centre = 200.0
    if len(seg) > 512:
        spec = np.abs(np.fft.rfft(seg, 1 << (len(seg) - 1).bit_length()))
        f = np.arange(len(spec)) * (RATE / (2.0 * (len(spec) - 1)))
        keep = f >= 20
        if spec[keep].sum() > 0:
            centre = max(200.0, float((spec[keep] * f[keep]).sum() / spec[keep].sum()))
    # How much of it sits between 770 Hz and 2.3 kHz (Bark 7 to 14, weighted towards the middle), frame by frame,
    # compressed the way loudness is: a stand-in for the Zwicker loudness the original sums over that band.
    y = x[4097:] if len(x) - 4097 >= 1024 else np.concatenate([x[4097:], np.zeros(1024 - (len(x) - 4097))])
    frames = np.lib.stride_tricks.sliding_window_view(y, 1024)[::512] * np.hanning(1024)
    f = np.fft.rfftfreq(1024, 1 / RATE)
    bark = 26.81 * f / (1960 + f) - 0.53
    weight = np.exp(-0.5 * ((bark - 10.5) / 1.6) ** 2) * ((bark >= 7) & (bark < 14))
    mid = ((np.abs(np.fft.rfft(frames, axis=1)) ** 2 / 1024) * weight).sum(axis=1) ** 0.3
    mid = float(np.average(mid, weights=np.sqrt((frames ** 2).mean(axis=1)) + 1e-12))
    return float(np.log10(widest)), float(np.log10(centre)), float(np.log10(rise[0])), float(np.log10(mid + 1e-15))


def hardness(x: np.ndarray) -> float | None:
    """How hard one sound is (mono, at RATE). None when it cannot be said (silence, no rise to time)."""
    parts = _hard_parts(x)
    if parts is None:
        return None
    return float(np.dot(parts + (1.0,), [13.340104719734041, 19.595254936689663, -5.181038862828132,
                                         11.059368955086187, -63.961081715674865]))
