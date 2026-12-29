"""Homelab server: upload page + job queue + library, serving the viewer.

    threads serve --data /data --port 8080
    threads serve --data /data --library-only   # store + view results, no models

Library-only mode runs no models: conversations are processed elsewhere (in a
browser, or `threads process` on a laptop) and uploaded as finished
.threads.json results. It may sit behind a reverse proxy, so it refuses to start
without a login.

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

Without a login, only requests addressed to localhost or a bare IP are answered
(a web page you visit can't use DNS tricks to read the library); list other
names you use for the server in THREADS_HOSTS, comma-separated.
THREADS_TRUST_PROXY=1: take the client address from the reverse proxy's
header (only when the port is reachable by the proxy alone).
"""


import base64
import ipaddress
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


MAX_AUDIO = int(os.environ.get("THREADS_MAX_AUDIO_GB", "4")) << 30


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
        if not (id.isascii() and id.isalnum()):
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
        ext = Path(filename).suffix.lower()
        ext = ext if 1 < len(ext) <= 8 and ext[1:].isascii() and ext[1:].isalnum() else ".bin"
        size = 0
        with open(d / f"audio{ext}", "wb") as f:
            while chunk := fileobj.read(1 << 20):
                size += len(chunk)
                if size > MAX_AUDIO:
                    f.close()
                    shutil.rmtree(d)
                    raise ValueError(f"recording is larger than {MAX_AUDIO >> 30} GB")
                f.write(chunk)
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
    # 10 minutes, refuse it for the rest of the window. Behind a reverse proxy the
    # client address arrives in a header; bind the port to localhost so only the
    # proxy can set it.
    failures: dict[str, collections.deque] = collections.defaultdict(collections.deque)
    trust_proxy = os.environ.get("THREADS_TRUST_PROXY") == "1"
    extra_hosts = {h.strip().lower() for h in os.environ.get("THREADS_HOSTS", "").split(",") if h.strip()}

    def client_ip(request: Request) -> str:
        direct = request.client.host if request.client else "?"
        if not trust_proxy:  # anyone can send these headers; only a proxy in front makes them true
            return direct
        return (request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "").split(",")[0].strip()
                or direct)

    def host_ok(request: Request) -> bool:
        """Without a login, answer only to names a DNS-rebinding page can't borrow."""
        host = (request.headers.get("host") or "").lower()
        name = host.rsplit(":", 1)[0] if not host.endswith("]") else host
        name = name.strip("[]")
        if name in ("localhost", *extra_hosts) or name.endswith(".localhost"):
            return True
        try:
            ipaddress.ip_address(name)
            return True
        except ValueError:
            return False

    def cross_site(request: Request) -> bool:
        """A write that a browser made on behalf of some other site (CSRF).

        Browsers attach a saved login to cross-site form posts, so a page you
        visit could otherwise queue jobs or add conversations. The CLI sends
        neither header and is unaffected."""
        if request.method in ("GET", "HEAD", "OPTIONS"):
            return False
        site = request.headers.get("sec-fetch-site")
        if site is not None:
            return site not in ("same-origin", "none")
        origin = request.headers.get("origin")
        if origin:
            return origin.split("://", 1)[-1].lower() != (request.headers.get("host") or "").lower()
        return False

    @app.middleware("http")
    async def basic_auth(request: Request, call_next):
        if not (user and password) and not host_ok(request):
            return Response("unknown host name: add it to THREADS_HOSTS, or set a login", status_code=421)
        if cross_site(request):
            return Response("cross-site request refused", status_code=403)
        if user and password:
            ip, now = client_ip(request), time.time()
            if len(failures) > 10_000:  # forget stale addresses rather than grow forever
                for k in [k for k, v in failures.items() if not v or now - v[-1] > 600]:
                    del failures[k]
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
        names_l = [n.strip()[:60] for n in names.split(",") if n.strip()][:20]
        try:
            return jobs.create(file.filename or "audio", file.file, title[:200], names_l, speakers, start, duration or None)
        except ValueError as e:
            raise HTTPException(413, str(e))

    MAX_UPLOAD = 50 << 20  # a 3 h conversation is a few MB

    @app.post("/api/conversations")
    async def upload_conversation(request: Request):
        """A finished .threads.json, processed in a browser or by `threads process`."""
        try:
            declared = int(request.headers.get("content-length") or 0)
        except ValueError:
            raise HTTPException(400, "bad content-length")
        if declared > MAX_UPLOAD:
            raise HTTPException(413, "too large")
        parts, size = [], 0
        async for chunk in request.stream():  # count as it arrives: a chunked upload has no length
            size += len(chunk)
            if size > MAX_UPLOAD:
                raise HTTPException(413, "too large")
            parts.append(chunk)
        body = b"".join(parts)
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
        try:
            body = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise HTTPException(400, "not JSON")
        try:
            j = jobs.get(id)
        except (OSError, KeyError):
            raise HTTPException(404)
        if not isinstance(body, dict):
            raise HTTPException(400, "expected an object")
        upd: dict[str, Any] = {}
        if "title" in body:
            if not isinstance(body["title"], str) or not body["title"].strip():
                raise HTTPException(400, "title must be text")
            upd["title"] = body["title"].strip()[:200]
        if "names" in body:
            n = body["names"]
            if not (isinstance(n, list) and len(n) <= 20 and all(isinstance(x, str) for x in n)):
                raise HTTPException(400, "names must be a list of text")
            upd["names"] = [x.strip()[:60] for x in n]
        res = jobs.dir(id) / "result.threads.json"
        if res.exists():
            log = json.loads(res.read_text())
            if "title" in upd:
                log["meta"]["title"] = upd["title"]
            if "names" in upd:
                for i, s in enumerate(log["meta"].get("speakers") or []):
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
    # proxy_headers off: whether to believe X-Forwarded-For is THREADS_TRUST_PROXY's call (see client_ip)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", proxy_headers=False)
