"""Transcription (faster-whisper), diarization (sherpa-onnx), and merging the two."""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from . import models, progress
from .audio import SR


def _progress(label: str, done: float, total: float, t0: float) -> None:
    progress.report(label, done, total, t0)


def transcribe(x: np.ndarray, model: str = "small.en", language: str | None = "en", beam: int = 1, threads: int = 0) -> list[dict]:
    from faster_whisper import WhisperModel

    m = WhisperModel(model, device="auto", compute_type="auto", cpu_threads=threads or os.cpu_count() or 4)
    segments, _ = m.transcribe(
        x,
        language=language,
        beam_size=beam,
        vad_filter=True,
        word_timestamps=True,
        condition_on_previous_text=False,  # avoids repetition loops on long audio
    )
    total, t0, out = len(x) / SR, time.time(), []
    for s in segments:
        out.append({
            "start": s.start, "end": s.end, "text": s.text.strip(),
            "words": [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])],
        })
        _progress("transcribe", min(s.end, total), total, t0)
    progress.done()
    return out


def diarize(x: np.ndarray, num_speakers: int = 2, threshold: float = 0.5, threads: int = 0) -> list[dict]:
    import sherpa_onnx

    n = threads or min(8, os.cpu_count() or 4)
    cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(models.segmentation_model())),
            num_threads=n,
        ),
        embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(models.embedding_model()), num_threads=n),
        clustering=sherpa_onnx.FastClusteringConfig(num_clusters=num_speakers or -1, threshold=threshold),
        min_duration_on=0.3,
        min_duration_off=0.5,
    )
    if not cfg.validate():
        raise RuntimeError("bad diarization config")
    sd = sherpa_onnx.OfflineSpeakerDiarization(cfg)
    t0 = time.time()

    def cb(done: int, total: int) -> int:
        _progress("speakers", done, max(total, 1), t0)
        return 0

    res = sd.process(x, callback=cb).sort_by_start_time()
    progress.done()
    return [{"start": r.start, "end": r.end, "speaker": f"s{r.speaker}"} for r in res]


def merge(transcript: list[dict], turns: list[dict], max_len: float = 30.0) -> list[dict]:
    """Give every word a speaker (largest overlap with a diarization turn), then
    group consecutive same-speaker words into utterances."""
    words = [w for s in transcript for w in s["words"]]
    starts = np.array([t["start"] for t in turns]) if turns else np.array([])
    j = 0
    prev = turns[0]["speaker"] if turns else "s0"
    for w in words:
        # Turns are sorted; advance a cursor and check a small neighbourhood.
        while j < len(turns) - 1 and turns[j]["end"] < w["start"] - 5:
            j += 1
        best, overlap = None, 0.0
        for t in turns[j : j + 6]:
            o = min(w["end"], t["end"]) - max(w["start"], t["start"])
            if o > overlap:
                best, overlap = t["speaker"], o
        if best is None and len(starts):
            k = int(np.argmin(np.abs(starts - w["start"])))
            if abs(turns[k]["start"] - w["start"]) < 1.0:
                best = turns[k]["speaker"]
        w["speaker"] = best or prev
        prev = w["speaker"]

    utts: list[dict] = []
    for w in words:
        u = utts[-1] if utts else None
        gap = w["start"] - u["t_end"] if u else 0
        too_long = u and (w["end"] - u["t"] > max_len) and u["text"].rstrip().endswith((".", "?", "!"))
        if not u or w["speaker"] != u["speaker"] or gap > 2.0 or too_long:
            utts.append({"t": w["start"], "t_end": w["end"], "speaker": w["speaker"], "text": w["word"].strip()})
        else:
            u["text"] += w["word"]
            u["t_end"] = w["end"]
    for u in utts:
        u["t"], u["t_end"], u["text"] = round(u["t"], 2), round(u["t_end"], 2), u["text"].strip()
    return utts


# ---------------------------------------------------------------------------
# Fast speakers: reuse the transcript's word timings instead of scanning the
# whole recording. Speech is cut at pauses into 1-6 s pieces, each gets one
# voice embedding, and the embeddings are clustered into N speakers.
# ~10x cheaper than sliding-window diarization; simple enough to port to JS.
# ---------------------------------------------------------------------------
def _pieces(transcript: list[dict], min_len=1.0, max_len=6.0, gap=0.35) -> list[tuple[float, float]]:
    words = [w for s in transcript for w in s["words"]]
    out, cur = [], None
    for w in words:
        if cur and (w["start"] - cur[1] > gap or w["end"] - cur[0] > max_len):
            out.append(cur)
            cur = None
        cur = [cur[0], w["end"]] if cur else [w["start"], w["end"]]
    if cur:
        out.append(cur)
    return [(a, b) for a, b in out if b - a >= 0.3] if out else []


def _kmeans_cos(X: np.ndarray, w: np.ndarray, k: int, restarts: int = 8, iters: int = 50, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best, best_score = None, -np.inf
    for _ in range(restarts):
        c = [X[rng.choice(len(X), p=w / w.sum())]]
        for _ in range(1, k):  # k-means++ on cosine distance
            d = 1 - np.max(X @ np.array(c).T, axis=1)
            p = (d.clip(0) ** 2) * w
            c.append(X[rng.choice(len(X), p=p / p.sum())] if p.sum() > 0 else X[rng.integers(len(X))])
        C = np.array(c)
        for _ in range(iters):
            lab = np.argmax(X @ C.T, axis=1)
            newC = np.array([(X[lab == j] * w[lab == j, None]).sum(0) if np.any(lab == j) else C[j] for j in range(k)])
            newC /= np.linalg.norm(newC, axis=1, keepdims=True) + 1e-9
            if np.allclose(newC, C):
                break
            C = newC
        score = float((np.max(X @ C.T, axis=1) * w).sum())
        if score > best_score:
            best, best_score = lab, score
    return best


def speakers_fast(x: np.ndarray, transcript: list[dict], num_speakers: int = 2, threads: int = 0) -> list[dict]:
    import sherpa_onnx

    pieces = _pieces(transcript)
    if not pieces:
        return []
    ext = sherpa_onnx.SpeakerEmbeddingExtractor(sherpa_onnx.SpeakerEmbeddingExtractorConfig(
        model=str(models.embedding_model()), num_threads=threads or min(8, os.cpu_count() or 4)))
    embs, t0 = [], time.time()
    for i, (a, b) in enumerate(pieces):
        # Pad very short pieces with surrounding audio so the embedding has something to work with.
        mid, half = (a + b) / 2, max((b - a) / 2, 0.75)
        seg = x[max(0, int((mid - half) * SR)):int((mid + half) * SR)]
        st = ext.create_stream()
        st.accept_waveform(SR, seg)
        st.input_finished()
        embs.append(np.array(ext.compute(st), dtype=np.float32))
        if i % 20 == 0:
            _progress("speakers", i + 1, len(pieces), t0)
    progress.done()
    X = np.array(embs)
    X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    w = np.array([b - a for a, b in pieces])
    lab = _kmeans_cos(X, w, max(1, num_speakers))
    # Smooth: a very short piece sandwiched between two pieces of the same other speaker follows them.
    for i in range(1, len(lab) - 1):
        if lab[i - 1] == lab[i + 1] != lab[i] and w[i] < 1.0:
            lab[i] = lab[i - 1]
    return [{"start": a, "end": b, "speaker": f"s{int(l)}"} for (a, b), l in zip(pieces, lab)]
