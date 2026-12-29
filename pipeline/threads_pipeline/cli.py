"""threads: turn a recorded conversation into a topic-tree event log, offline.

    threads process talk.mp3 --duration 15:00 --names "Sam,Me" --viewer ../viewer
    threads serve --data ./data          # homelab: upload page + job queue + viewer
    threads upload talk.threads.json --server https://threads.example.com

Each stage caches its output in the work directory, so re-running only redoes
what's missing (or what you ask for with --redo).
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path

from . import models
from .pipeline import STAGES, Options, run


def parse_time(s: str | None) -> float | None:
    if s is None:
        return None
    v = 0.0
    for p in str(s).split(":"):
        v = v * 60 + float(p)
    return v


def publish(log: dict, name: str, viewer: Path) -> Path:
    """Drop the log into the viewer's private (git-ignored) data folder and list it."""
    d = viewer / "public" / "data" / "private"
    d.mkdir(parents=True, exist_ok=True)
    out = d / f"{name}.threads.json"
    out.write_text(json.dumps(log))
    idx = d / "index.json"
    names = json.loads(idx.read_text()) if idx.exists() else []
    if out.name not in names:
        names.append(out.name)
    idx.write_text(json.dumps(names))
    return out


def upload(log: dict, server: str, title: str | None = None, user: str | None = None) -> dict:
    """Send a finished conversation to a `threads serve` server (only the result, never audio).

    Login: --user / THREADS_USER, password from THREADS_PASSWORD or a prompt. Behind
    Cloudflare Access, also set CF_ACCESS_CLIENT_ID and CF_ACCESS_CLIENT_SECRET (a
    service token).
    """
    import requests

    user = user or os.environ.get("THREADS_USER")
    password = os.environ.get("THREADS_PASSWORD") if user else None
    if user and not password:
        password = getpass.getpass(f"password for {user} at {server}: ")
    headers = {"content-type": "application/json"}
    if os.environ.get("CF_ACCESS_CLIENT_ID"):
        headers["CF-Access-Client-Id"] = os.environ["CF_ACCESS_CLIENT_ID"]
        headers["CF-Access-Client-Secret"] = os.environ.get("CF_ACCESS_CLIENT_SECRET", "")
    r = requests.post(server.rstrip("/") + "/api/conversations", params={"title": title} if title else None,
                      data=json.dumps(log), headers=headers, auth=(user, password) if user else None,
                      timeout=120, allow_redirects=False)
    if r.status_code == 401:
        raise SystemExit("upload refused: wrong or missing login (--user, THREADS_USER / THREADS_PASSWORD)")
    if r.is_redirect or "text/html" in r.headers.get("content-type", ""):
        raise SystemExit("upload got a login page instead of the server: if Cloudflare Access is in front, "
                         "set CF_ACCESS_CLIENT_ID and CF_ACCESS_CLIENT_SECRET (a service token)")
    if r.status_code >= 300:
        raise SystemExit(f"upload failed: HTTP {r.status_code} {r.text[:200]}")
    return r.json()


def add_pipeline_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--speakers", type=int, default=2, help="number of speakers (0 = estimate, 1 = skip speaker separation)")
    p.add_argument("--speaker-mode", choices=["fast", "full"], default="fast",
                   help="fast: embeddings of transcript pieces (default); full: sliding-window diarization (slower)")
    p.add_argument("--speaker-threshold", type=float, default=0.5)
    p.add_argument("--whisper", default="small.en",
                   help="faster-whisper model (tiny.en, base.en, small.en, medium.en, distil-large-v3, large-v3-turbo)")
    p.add_argument("--language", default="en")
    p.add_argument("--beam", type=int, default=1)
    p.add_argument("--llm-model", default=models.DEFAULT_LLM, help="local .gguf path or hf_repo:file.gguf")
    p.add_argument("--llm-url", help="use an OpenAI-compatible server instead, e.g. http://localhost:11434/v1")
    p.add_argument("--llm-name", help="model name for --llm-url")
    p.add_argument("--window", type=float, default=60, help="seconds of transcript per LLM call")
    p.add_argument("--second-pass", action="store_true",
                   help="experimental whole-conversation review (recurring threads, groups); needs a bigger model to help")


def options_from(a: argparse.Namespace, **extra) -> Options:
    return Options(
        speakers=a.speakers, speaker_mode=a.speaker_mode, speaker_threshold=a.speaker_threshold,
        whisper=a.whisper, language=a.language or None, beam=a.beam,
        llm_model=a.llm_model, llm_url=a.llm_url, llm_name=a.llm_name,
        window=a.window, consolidate=a.second_pass, **extra,
    )


def cmd_process(a: argparse.Namespace) -> None:
    audio = Path(a.audio).expanduser()
    start, dur = parse_time(a.start) or 0.0, parse_time(a.duration)
    name = a.name or audio.stem + (f"_{int(start)}s" if start else "") + (f"_{int(dur)}s" if dur else "")
    work = Path(a.out or Path("threads-out") / name).expanduser()
    print(f"work dir: {work}")
    t = time.time()
    o = options_from(a, name=name, title=a.title or "", start=start, duration=dur,
                     names=[n.strip() for n in (a.names or "").split(",") if n.strip()], redo=set(a.redo or []))
    log = run(audio, work, o)
    print(f"finished in {(time.time() - t) / 60:.1f} min -> {work / (name + '.threads.json')}")
    if a.viewer:
        print(f"published to viewer: {publish(log, name, Path(a.viewer).expanduser())}")
    if a.upload:
        print(f"uploaded to {a.upload}: {upload(log, a.upload, a.title, a.user)['title']}")


def cmd_upload(a: argparse.Namespace) -> None:
    for f in a.files:
        log = json.loads(Path(f).expanduser().read_text())
        print(f"{f} -> {a.server}: {upload(log, a.server, a.title, a.user)['title']}")


def cmd_serve(a: argparse.Namespace) -> None:
    from .server import serve

    serve(a)


def cmd_models(a: argparse.Namespace) -> None:
    """Pre-download every model (e.g. before going offline, or while building a Docker image)."""
    print(f"cache: {models.CACHE}")
    models.segmentation_model()
    models.embedding_model()
    from faster_whisper import WhisperModel

    WhisperModel(a.whisper, device="cpu", compute_type="int8")
    if not a.no_llm:
        print(models.llm_file(a.llm_model))
    print("all models ready")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="threads", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("process", help="audio file -> .threads.json")
    pr.add_argument("audio")
    pr.add_argument("-o", "--out", help="work directory (default ./threads-out/<name>)")
    pr.add_argument("--name", help="name for outputs (default: file stem + slice)")
    pr.add_argument("--title")
    pr.add_argument("--start", help="start offset, seconds or [h:]mm:ss")
    pr.add_argument("--duration", help="only process this much, seconds or [h:]mm:ss")
    pr.add_argument("--names", help="comma-separated names, most-talkative first")
    add_pipeline_args(pr)
    pr.add_argument("--redo", nargs="*", choices=STAGES)
    pr.add_argument("--viewer", help="path to the viewer folder; publishes the result into it")
    pr.add_argument("--upload", metavar="SERVER", help="also upload the result to a threads server, e.g. https://threads.example.com")
    pr.add_argument("--user", help="login for --upload (default THREADS_USER)")
    pr.set_defaults(fn=cmd_process)

    up = sub.add_parser("upload", help="send finished .threads.json files to a threads server")
    up.add_argument("files", nargs="+")
    up.add_argument("--server", required=True, help="e.g. https://threads.example.com")
    up.add_argument("--title", help="title (default: the file's own)")
    up.add_argument("--user", help="login (default THREADS_USER; password from THREADS_PASSWORD or a prompt)")
    up.set_defaults(fn=cmd_upload)

    sv = sub.add_parser("serve", help="homelab server: upload page, job queue, viewer")
    sv.add_argument("--data", default="./threads-data", help="where uploads, work dirs and results live")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8080)
    sv.add_argument("--viewer-dist", help="built viewer (viewer/dist); default: bundled or ../viewer/dist")
    sv.add_argument("--library-only", action="store_true",
                    help="store and show uploaded results only: no models, no processing (needs a login)")
    add_pipeline_args(sv)
    sv.set_defaults(fn=cmd_serve)

    md = sub.add_parser("models", help="download all models ahead of time")
    md.add_argument("--whisper", default="small.en")
    md.add_argument("--llm-model", default=models.DEFAULT_LLM)
    md.add_argument("--no-llm", action="store_true")
    md.set_defaults(fn=cmd_models)

    a = p.parse_args(argv)
    try:
        a.fn(a)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
