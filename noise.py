"""Synthetic workshop noise, the same on every run: a motor hum, broadband rumble and metal clanks."""

import zlib

import numpy as np

RATE = 16000


def workshop(samples: int, seed: str) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(seed.encode()))
    t = np.arange(samples) / RATE
    spectrum = np.fft.rfft(rng.standard_normal(samples))
    spectrum /= np.sqrt(np.maximum(np.fft.rfftfreq(samples, 1 / RATE), 40.0))  # pink above 40 Hz
    rumble = np.fft.irfft(spectrum, samples)
    hum = sum(np.sin(2 * np.pi * 49 * k * t + rng.uniform(0, 6)) / k for k in range(1, 12))
    hum *= 1 + 0.3 * np.sin(2 * np.pi * 1.7 * t)
    clanks = np.zeros(samples)
    for at in rng.integers(0, samples, max(1, int(samples / RATE * 1.5))):
        tail = np.arange(min(samples - at, RATE // 3)) / RATE
        for freq in rng.uniform(900, 5200, 4):
            clanks[at : at + len(tail)] += np.exp(-tail * 18) * np.sin(2 * np.pi * freq * tail)
    return sum(part / np.sqrt((part**2).mean()) * gain for part, gain in ((rumble, 1.0), (hum, 0.6), (clanks, 0.7)))


def mix(speech: np.ndarray, snr_db: float | None, seed: str) -> np.ndarray:
    """``speech`` with noise at ``snr_db`` (``None``: clean); level is measured where there is speech."""
    if snr_db is None:
        return speech
    noise = workshop(len(speech), seed)
    level = np.sqrt((speech[np.abs(speech) > 1e-3] ** 2).mean())
    out = speech + noise * level / np.sqrt((noise**2).mean()) / 10 ** (snr_db / 20)
    return out / max(1.0, np.abs(out).max() / 0.95)
