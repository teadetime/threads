"""Homelab server: upload page + job queue + library, serving the viewer.

    threads serve --data /data --port 8080
    threads serve --data /data --library-only   # store + view results, no models

Library-only mode runs no models: conversations are processed elsewhere (in a
browser, or `threads process` on a laptop) and uploaded as finished
.threads.json results. Meant for a small server on the open internet (behind
Caddy / Cloudflare), so it refuses to start without a login.

Layout under --data:
    jobs/<id>/job.json            status, options, progress
    jobs/<id>/audio.<ext>         the upload (never leaves this machine)
    jobs/<id>/<stage files>       transcript, speakers, topics … (cached)
    jobs/<id>/result.threads.json

One worker processes jobs in order (the pipeline is CPU-bound). Jobs that were
queued or running when the server stopped are resumed on start; finished
stages are cached, so a resume only redoes the interrupted stage.

Login: set THREADS_USER and THREADS_PASSWORD (HTTP basic auth). Required in
library-only mode unless THREADS_ALLOW_NO_AUTH=1.
"""


import base64
import collections
import json
import os
import queue
import secrets
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from . import progress
from .pipeline import Options, run


class Jobs:
    def __init__(self, root: Path, defaults: Options, process: bool = True):
        self.root = root / "jobs"
        self.root.mkdir(parents=True, exist_ok=True)
        self.defaults = defaults
        self.q: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.current: str | None = None
        self._last_write = 0.0
        if not process:  # library-only: nothing is ever processed here
            return
        for j in sorted(self.all(), key=lambda j: j["created"]):
            if j["status"] in ("queued", "running"):
                self.update(j["id"], status="queued", message="resuming after restart")
                self.q.put(j["id"])
        threading.Thread(target=self._worker, daemon=True).start()

    # --- storage ---------------------------------------------------------------
    def dir(self, id: str) -> Path:
        if not id.isalnum():
            raise KeyError(id)
        return self.root / id

    def get(self, id: str) -> dict:
        return json.loads((self.dir(id) / "job.json").read_text())

    def all(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            try:
                out.append(json.loads((d / "job.json").read_text()))
            except (OSError, json.JSONDecodeError):
                pass
        return sorted(out, key=lambda j: j["created"], reverse=True)

    def update(self, id: str, **kw) -> dict:
        with self.lock:
            j = self.get(id)
            j.update(kw)
            tmp = self.dir(id) / "job.json.tmp"
            tmp.write_text(json.dumps(j, indent=1))
            tmp.replace(self.dir(id) / "job.json")
            return j

    def create(self, filename: str, fileobj, title: str, names: list[str], speakers: int,
               start: float, duration: float | None) -> dict:
        id = uuid.uuid4().hex[:12]
        d = self.dir(id)
        d.mkdir(parents=True)
        ext = Path(filename).suffix.lower()[:8] or ".bin"
        with open(d / f"audio{ext}", "wb") as f:
            shutil.copyfileobj(fileobj, f, 1 << 20)
        job = {"id": id, "title": title or Path(filename).stem, "filename": filename, "audio": f"audio{ext}",
               "names": names, "speakers": speakers, "start": start, "duration": duration,
               "status": "queued", "stage": "queued", "progress": 0.0, "message": "", "error": None,
               "created": time.time(), "finished": None}
        (d / "job.json").write_text(json.dumps(job, indent=1))
        self.q.put(id)
        return job

    def add_result(self, log: dict, title: str) -> dict:
        """Store a conversation processed elsewhere (browser or CLI) as a finished job."""
        id = uuid.uuid4().hex[:12]
        d = self.dir(id)
        d.mkdir(parents=True)
        (d / "result.threads.json").write_text(json.dumps(log))
        now = time.time()
        src = (log.get("meta") or {}).get("source") or {}
        job = {"id": id, "title": title, "filename": src.get("file") or "", "kind": "upload",
               "processed": src.get("processed") or "elsewhere",
               "names": [s.get("name") for s in (log.get("meta") or {}).get("speakers", [])],
               "status": "done", "stage": "done", "progress": 1.0, "message": "", "error": None,
               "created": now, "finished": now}
        (d / "job.json").write_text(json.dumps(job, indent=1))
        return job

    def delete(self, id: str) -> None:
        if id == self.current:
            raise RuntimeError("job is running")
        shutil.rmtree(self.dir(id))

    # --- worker ------------------------------------------------------------------
    def _worker(self) -> None:
        while True:
            id = self.q.get()
            try:
                job = self.get(id)
            except (OSError, KeyError, json.JSONDecodeError):
                continue  # deleted while queued
            self.current = id
            self.update(id, status="running", started=time.time(), error=None)

            def hook(stage: str, frac: float, msg: str) -> None:
                now = time.time()
                if now - self._last_write > 1.0 or frac in (0.0, 1.0):
                    self._last_write = now
                    self.update(id, stage=stage, progress=round(frac, 4), message=msg)

            progress.set_hook(hook)
            try:
                o = Options(**{**self.defaults.__dict__, "name": "result", "title": job["title"],
                               "names": job["names"], "speakers": job["speakers"],
                               "start": job["start"] or 0.0, "duration": job["duration"], "redo": set()})
                run(self.dir(id) / job["audio"], self.dir(id), o)
                self.update(id, status="done", stage="done", progress=1.0, finished=time.time())
            except Exception as e:  # keep the server alive; show the error in the UI
                traceback.print_exc()
                self.update(id, status="error", error=f"{type(e).__name__}: {e}")
            finally:
                progress.set_hook(None)
                self.current = None


def serve(a) -> None:
    import uvicorn
    from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
    from fastapi.responses import FileResponse, JSONResponse, Response
    from fastapi.staticfiles import StaticFiles

    from .cli import options_from

    data = Path(a.data).expanduser()
    library_only = bool(getattr(a, "library_only", False))
    user, password = os.environ.get("THREADS_USER"), os.environ.get("THREADS_PASSWORD")
    if library_only and not (user and password) and os.environ.get("THREADS_ALLOW_NO_AUTH") != "1":
        raise SystemExit("library-only mode is meant for a public server: set THREADS_USER and THREADS_PASSWORD "
                         "(or THREADS_ALLOW_NO_AUTH=1 if something else in front already requires a login)")
    if not (user and password):
        print("warning: no login set (THREADS_USER / THREADS_PASSWORD): anyone who can reach this port sees every conversation")
    jobs = Jobs(data, options_from(a), process=not library_only)
    app = FastAPI(title="threads")

    # Slow down password guessing: after 10 failed logins from one address in
    # 10 minutes, refuse it for the rest of the window. Behind Caddy/Cloudflare the
    # client address arrives in a header; bind the port to localhost so only the
    # proxy can set it.
    failures: dict[str, collections.deque] = collections.defaultdict(collections.deque)

    def client_ip(request: Request) -> str:
        return (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                or (request.client.host if request.client else "?"))

    @app.middleware("http")
    async def basic_auth(request: Request, call_next):
        if user and password:
            ip, now = client_ip(request), time.time()
            q = failures[ip]
            while q and now - q[0] > 600:
                q.popleft()
            if len(q) >= 10:
                return Response("too many failed logins, try again later", status_code=429)
            h = request.headers.get("authorization", "")
            ok = False
            if h.startswith("Basic "):
                try:
                    u, _, p = base64.b64decode(h[6:]).decode().partition(":")
                    ok = secrets.compare_digest(u, user) and secrets.compare_digest(p, password)
                except Exception:
                    ok = False
            if not ok:
                if h:
                    q.append(now)
                return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="threads"'})
        response = await call_next(request)
        # cross-origin isolation: lets the in-browser models use every CPU core
        response.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        response.headers["Cross-Origin-Embedder-Policy"] = "require-corp"
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"  # never let a CDN keep a conversation
        return response

    @app.get("/api/info")
    def info():
        return {"server": True, "processing": not library_only, "running": jobs.current,
                "defaults": {"whisper": a.whisper, "speakers": a.speakers}}

    @app.get("/api/jobs")
    def list_jobs():
        return jobs.all()

    @app.post("/api/jobs")
    def create_job(file: UploadFile = File(...), title: str = Form(""), names: str = Form(""),
                   speakers: int = Form(2), start: float = Form(0.0), duration: float | None = Form(None)):
        if library_only:
            raise HTTPException(403, "this server only stores results: process in the browser or with `threads process`, then upload")
        names_l = [n.strip() for n in names.split(",") if n.strip()]
        return jobs.create(file.filename or "audio", file.file, title, names_l, speakers, start, duration or None)

    MAX_UPLOAD = 50 << 20  # a 3 h conversation is a few MB

    @app.post("/api/conversations")
    async def upload_conversation(request: Request):
        """A finished .threads.json, processed in a browser or by `threads process`."""
        if int(request.headers.get("content-length") or 0) > MAX_UPLOAD:
            raise HTTPException(413, "too large")
        body = await request.body()
        if len(body) > MAX_UPLOAD:
            raise HTTPException(413, "too large")
        try:
            log: Any = json.loads(body)
        except json.JSONDecodeError:
            raise HTTPException(400, "not JSON")
        if not (isinstance(log, dict) and isinstance(log.get("meta"), dict) and isinstance(log.get("events"), list)):
            raise HTTPException(400, "not a .threads.json conversation")
        title = (request.query_params.get("title") or log["meta"].get("title") or "conversation").strip()[:200]
        log["meta"]["title"] = title
        return jobs.add_result(log, title)

    @app.get("/api/jobs/{id}")
    def get_job(id: str):
        try:
            return jobs.get(id)
        except (OSError, KeyError):
            raise HTTPException(404)

    @app.patch("/api/jobs/{id}")
    async def patch_job(id: str, request: Request):
        """Rename the conversation or the speakers without reprocessing."""
        body = await request.json()
        try:
            j = jobs.get(id)
        except (OSError, KeyError):
            raise HTTPException(404)
        upd = {k: body[k] for k in ("title", "names") if k in body}
        res = jobs.dir(id) / "result.threads.json"
        if res.exists():
            log = json.loads(res.read_text())
            if "title" in upd:
                log["meta"]["title"] = upd["title"]
            if "names" in upd:
                for i, s in enumerate(log["meta"]["speakers"]):
                    if i < len(upd["names"]) and upd["names"][i]:
                        s["name"] = upd["names"][i]
            res.write_text(json.dumps(log))
        return jobs.update(id, **upd) if upd else j

    @app.delete("/api/jobs/{id}")
    def delete_job(id: str):
        try:
            jobs.delete(id)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        except (OSError, KeyError):
            raise HTTPException(404)
        return {"ok": True}

    @app.get("/api/jobs/{id}/result")
    def result(id: str):
        try:
            p = jobs.dir(id) / "result.threads.json"
        except KeyError:
            raise HTTPException(404)
        if not p.exists():
            return JSONResponse({"error": "not ready"}, status_code=404)
        return FileResponse(p, media_type="application/json")

    dist = Path(a.viewer_dist or os.environ.get("THREADS_VIEWER") or Path(__file__).resolve().parents[2] / "viewer" / "dist")
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="viewer")
    else:
        print(f"note: no built viewer at {dist}; API only (build with: cd viewer && npm run build)")

    print(f"threads server{' (library only)' if library_only else ''}: http://{a.host}:{a.port}  data: {data}")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
