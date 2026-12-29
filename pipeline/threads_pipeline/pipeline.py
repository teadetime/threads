"""The whole pipeline as one function, used by both the CLI and the server.

Every stage caches its output in `work`, so re-running only redoes what's
missing (or what's listed in `redo`). The two long stages also save as they
go (transcript_progress.jsonl, topics_progress.jsonl), so an interrupted run
on a long recording picks up mid-stage instead of starting the stage over.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import models, progress


@dataclass
class Options:
    name: str = ""
    title: str = ""
    start: float = 0.0
    duration: float | None = None
    speakers: int = 2              # 0 = estimate (full mode only), 1 = skip
    speaker_mode: str = "fast"     # "fast" (transcript-based) or "full" (sliding-window diarization)
    speaker_threshold: float = 0.5
    names: list[str] = field(default_factory=list)
    whisper: str = "small.en"
    language: str | None = "en"
    beam: int = 1
    llm_model: str = models.DEFAULT_LLM
    llm_url: str | None = None
    llm_name: str | None = None
    window: float = 60.0
    consolidate: bool = False      # second pass; weak with small models, see README
    redo: set[str] = field(default_factory=set)


STAGES = ["transcribe", "speakers", "topics", "consolidate"]


def _load(p: Path):
    return json.loads(p.read_text())


def _save(p: Path, data) -> None:
    p.write_text(json.dumps(data, indent=1, ensure_ascii=False))


def run(audio_path: str | Path, work: str | Path, o: Options) -> dict:
    audio_path, work = Path(audio_path).expanduser(), Path(work).expanduser()
    work.mkdir(parents=True, exist_ok=True)
    name = o.name or work.name
    redo = set(o.redo)
    for i, s in enumerate(STAGES):  # redoing a stage redoes everything after it
        if s in redo:
            redo.update(STAGES[i:])

    f_tr, f_sp, f_ut = work / "transcript.json", work / "speakers.json", work / "utterances.json"
    f_ev, f_dg, f_cons = work / "topic_events.json", work / "topic_digest.json", work / "consolidated_events.json"
    x = None

    def audio():
        nonlocal x
        if x is None:
            from .audio import SR, load

            progress.stage("decode", f"{audio_path.name} (start {o.start:.0f}s, duration {o.duration or 'all'})")
            x = load(str(audio_path), o.start, o.duration)
            progress.stage("decode", f"{len(x) / SR / 60:.1f} min of audio")
        return x

    from .speech import diarize, merge, speakers_fast, transcribe

    if not f_tr.exists() or "transcribe" in redo:
        progress.stage("transcribe", f"whisper '{o.whisper}'")
        f_tck = work / "transcript_progress.jsonl"  # segments so far: a re-run resumes
        if "transcribe" in redo:
            f_tck.unlink(missing_ok=True)
        _save(f_tr, transcribe(audio(), model=o.whisper, language=o.language, beam=o.beam, checkpoint=f_tck))
        f_tck.unlink(missing_ok=True)
    if not f_sp.exists() or "speakers" in redo:
        if o.speakers == 1:
            _save(f_sp, [])
        elif o.speaker_mode == "full":
            progress.stage("speakers", f"full diarization ({o.speakers or 'auto'})")
            _save(f_sp, diarize(audio(), num_speakers=o.speakers, threshold=o.speaker_threshold))
        else:
            progress.stage("speakers", f"fast ({o.speakers or 2})")
            _save(f_sp, speakers_fast(audio(), _load(f_tr), num_speakers=o.speakers or 2))
    utts = merge(_load(f_tr), _load(f_sp))
    _save(f_ut, utts)

    ids = sorted({u["speaker"] for u in utts}, key=lambda s: -sum(u["t_end"] - u["t"] for u in utts if u["speaker"] == s))
    speakers = {s: (o.names[i] if i < len(o.names) else f"Speaker {chr(65 + i)}") for i, s in enumerate(ids)}

    llm = None

    def get_llm():
        nonlocal llm
        if llm is None:
            from .llm import LLM

            progress.stage("model", "loading the local LLM")
            llm = LLM(model=o.llm_model, url=o.llm_url, url_model=o.llm_name)
        return llm

    if not f_ev.exists() or not f_dg.exists() or "topics" in redo:
        from .topics import track

        progress.stage("topics", "minute by minute")
        f_ck = work / "topics_progress.jsonl"  # one saved answer per window: a re-run resumes
        if "topics" in redo:
            f_ck.unlink(missing_ok=True)
        events, digest = track(utts, get_llm(), speakers, window_s=o.window, debug_path=work / "topics_debug.jsonl",
                               checkpoint=f_ck, model_id=f"{o.llm_url or ''}|{o.llm_name or ''}|{o.llm_model}")
        _save(f_ev, events)
        _save(f_dg, digest)
        f_ck.unlink(missing_ok=True)
    events = _load(f_ev)

    final = events
    if o.consolidate:
        if not f_cons.exists() or "consolidate" in redo:
            from .consolidate import consolidate

            progress.stage("second pass", "recurring threads and groups")
            dbg: list = []
            _save(f_cons, consolidate(events, _load(f_dg), utts, get_llm(), speakers, debug=dbg))
            _save(work / "consolidate_debug.json", dbg)
        final = _load(f_cons)

    from .topics import event_log

    log = event_log(o.title or name, utts, final, speakers)
    log["meta"]["source"] = {"file": audio_path.name, "start": o.start, "duration": o.duration}
    _save(work / f"{name}.threads.json", log)
    progress.stage("done", f"{sum(e['type'] == 'node_create' for e in final)} topics")
    return log
