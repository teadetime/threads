"""Decode any audio/video file to 16 kHz mono float32 using PyAV (bundled ffmpeg)."""

from __future__ import annotations

import av
import numpy as np

SR = 16000


def load(path: str, start: float = 0.0, duration: float | None = None) -> np.ndarray:
    container = av.open(path)
    stream = container.streams.audio[0]
    if start > 0:
        container.seek(int(start / stream.time_base), stream=stream)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=SR)
    chunks: list[np.ndarray] = []
    need = int(duration * SR) if duration else None
    got = 0
    skip = None  # samples to drop after seeking to a keyframe before `start`
    for frame in container.decode(stream):
        if skip is None:
            skip = max(0, int(((start - float(frame.time or 0)) * SR))) if start > 0 else 0
        for out in resampler.resample(frame):
            a = out.to_ndarray().reshape(-1)
            if skip:
                drop = min(skip, len(a))
                a, skip = a[drop:], skip - drop
            chunks.append(a)
            got += len(a)
        if need and got >= need:
            break
    for out in resampler.resample(None):
        chunks.append(out.to_ndarray().reshape(-1))
    container.close()
    x = np.concatenate(chunks).astype(np.float32) / 32768.0
    return x[:need] if need else x
