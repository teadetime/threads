"""Incremental topic tracking: transcript windows -> tree operations -> event log."""

from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from . import progress
from .llm import LLM

_P = json.loads((Path(__file__).with_name("prompts.json")).read_text())["topics"]
SYSTEM, SCHEMA = _P["system"], _P["schema"]

COLORS = ["#7dd3fc", "#fca5a5", "#86efac", "#c4b5fd", "#fde68a", "#f9a8d4"]


def fmt(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t // 60 % 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60}:{t % 60:02d}"


def windows(utts: list[dict], seconds: float) -> list[list[dict]]:
    out, cur = [], []
    for u in utts:
        if cur and u["t_end"] - cur[0]["t"] > seconds and len(cur) >= 3:
            out.append(cur)
            cur = []
        cur.append(u)
    if cur:
        out.append(cur)
    return out


class Tree:
    def __init__(self):
        self.nodes: dict[str, dict] = {}
        self.order: list[str] = []
        self.current = "t0"
        self.events: list[dict] = []
        self._add("t0", None, "Conversation", 0.0, 0.0, None, None)
        self.visit("t0", 0.0)

    def _add(self, id, parent, label, spec, t, rel, by):
        self.nodes[id] = {"id": id, "parent": parent, "label": label, "children": [], "last": t, "created": t}
        self.order.append(id)
        if parent:
            self.nodes[parent]["children"].append(id)
        self.events.append({"t": t, "type": "node_create", "id": id, "parent": parent, "rel": rel,
                            "label": label, "specificity": round(spec, 2), "by": by, "summary": ""})

    def new(self, parent, label, spec, t, rel, by) -> str:
        id = f"t{len(self.order)}"
        self._add(id, parent, label, spec, t, rel, by)
        self.visit(id, t)
        return id

    def visit(self, id, t):
        self.current = id
        self.nodes[id]["last"] = t
        self.events.append({"t": t, "type": "visit", "node": id})

    def render(self) -> str:
        lines = []

        def walk(id, depth):
            n = self.nodes[id]
            mark = " ►" if id == self.current else ""
            lines.append(f"{'  ' * depth}- {id} {n['label']} (last {fmt(n['last'])}){mark}")
            for c in n["children"]:
                walk(c, depth + 1)

        walk("t0", 0)
        return "\n".join(lines)


def _fingerprint(utts: list[dict], speakers: dict[str, str], window_s: float, model_id: str) -> str:
    """What the saved answers depend on: change any of it and they no longer apply."""
    h = hashlib.sha256(json.dumps([utts, speakers, window_s, model_id, SYSTEM, SCHEMA],
                                  sort_keys=True, default=str).encode())
    return h.hexdigest()[:16]


def _load_checkpoint(path: Path | None, fp: str) -> list[dict]:
    """The model's answers for the windows already done, if they were for this input."""
    if not path or not path.exists():
        return []
    lines = path.read_text().splitlines()
    try:
        if not lines or json.loads(lines[0]).get("fingerprint") != fp:
            return []
        out = []
        for ln in lines[1:]:
            try:
                out.append(json.loads(ln)["res"])
            except (json.JSONDecodeError, KeyError):
                break  # a line cut off by a crash: redo from there
        return out
    except json.JSONDecodeError:
        return []


def track(utts: list[dict], llm: LLM, speakers: dict[str, str], window_s: float = 60.0,
          debug_path: Path | None = None, checkpoint: Path | None = None,
          model_id: str = "") -> tuple[list[dict], list[dict]]:
    """Returns (events, digest). The digest is one compact entry per window
    (what it was about, which topic, side mentions) for the second pass.

    With `checkpoint`, every window's answer is saved as it arrives; a re-run
    replays the saved answers (no model calls) and carries on from the first
    window without one. Replaying gives exactly the tree the first run built."""
    tree = Tree()
    wins = windows(utts, window_s)
    digest: list[dict] = []
    fp = _fingerprint(utts, speakers, window_s, model_id)
    saved = _load_checkpoint(checkpoint, fp)
    if saved:
        print(f"  topics: resuming after {len(saved)}/{len(wins)} saved windows", file=sys.stderr)
    ck = None
    if checkpoint:
        ck = open(checkpoint, "w")  # rewritten: keeps only lines that parse
        ck.write(json.dumps({"fingerprint": fp, "windows": len(wins)}) + "\n")
        for r in saved:
            ck.write(json.dumps({"res": r}) + "\n")
        ck.flush()
    dbg = open(debug_path, "a" if saved else "w") if debug_path else None
    prev_tail: list[dict] = []
    t0 = time.time()
    for wi, win in enumerate(wins):
        who = (lambda u: "") if len(speakers) <= 1 else (lambda u: f"{speakers.get(u['speaker'], u['speaker'])}: ")
        ctx = "\n".join(f"{who(u)}{u['text']}" for u in prev_tail) or "(start of conversation)"
        chunk = "\n".join(f"[{i}] {who(u)}{u['text']}" for i, u in enumerate(win))
        user = f"Topic tree (► = current):\n{tree.render()}\n\nJust before this chunk:\n{ctx}\n\nChunk ({fmt(win[0]['t'])}-{fmt(win[-1]['t_end'])}):\n{chunk}"
        if len(tree.order) == 1:
            user += "\n\nThe tree is empty: start with a \"new\" topic under t0 at line 0."
        replay = wi < len(saved)
        if replay:
            res, raw = copy.deepcopy(saved[wi]), None
        else:
            res, raw = llm.json(SYSTEM, user, SCHEMA)
            if ck:
                ck.write(json.dumps({"res": res}) + "\n")  # before apply(), which edits res
                ck.flush()
                os.fsync(ck.fileno())
        applied = apply(tree, win, res)
        side = []
        for m in res.get("side") or []:
            if isinstance(m, dict) and (m.get("what") or "").strip():
                u = win[min(max(int(m.get("line", 0)), 0), len(win) - 1)]
                side.append({"id": f"m{sum(len(d['side']) for d in digest) + len(side)}", "what": m["what"].strip(),
                             "t": u["t"], "t_end": u["t_end"], "speaker": u["speaker"]})
        digest.append({"t": win[0]["t"], "t_end": win[-1]["t_end"], "about": (res.get("about") or "").strip(),
                       "topic": tree.current, "side": side})
        if dbg and not replay:
            dbg.write(json.dumps({"window": wi, "t": win[0]["t"], "about": res.get("about"), "fits": res.get("fits_current"),
                                  "response": raw, "applied": applied}) + "\n")
            dbg.flush()
        if not replay:  # time estimate from this run's windows only (replays are instant)
            n = len(saved)
            progress.report("topics", wi + 1 - n, len(wins) - n, t0,
                            f"(window {wi + 1}/{len(wins)}, {len(tree.order)} topics)")
        else:
            t0 = time.time()
        prev_tail = win[-4:]
    progress.done()
    if dbg:
        dbg.close()
    if ck:
        ck.close()
    return tree.events, digest


def apply(tree: Tree, win: list[dict], res: dict) -> list[str]:
    """Validate model output against the tree and turn it into events. Returns a log."""
    log = []
    if res.get("fits_current") is False and not res.get("moves") and (res.get("about") or "").strip():
        res["moves"] = [{"line": 0, "op": "new", "parent": tree.nodes[tree.current]["parent"] or "t0",
                         "rel": "lateral", "label": res["about"].strip()[:60], "specificity": 0.5}]
        log.append("fallback: drift without a move")
    moves = sorted((m for m in res.get("moves", []) if isinstance(m, dict)), key=lambda m: m.get("line", 0))
    for m in moves:
        i = min(max(int(m.get("line", 0)), 0), len(win) - 1)
        t, by = win[i]["t"], win[i]["speaker"]
        op = m.get("op")
        if op == "new" and (m.get("label") or "").strip():
            parent = m.get("parent") if m.get("parent") in tree.nodes else tree.current
            spec = min(max(float(m.get("specificity", 0.5) or 0.5), 0.0), 1.0)
            rel = m.get("rel") if m.get("rel") in ("deepen", "lateral") else "deepen"
            id = tree.new(parent, m["label"].strip(), spec, t, rel, by)
            for r in (m.get("related") or [])[:2]:
                if r in tree.nodes and r not in (id, parent):
                    tree.events.append({"t": t, "type": "assoc", "a": id, "b": r, "weight": 0.6, "why": ""})
            log.append(f"new {id} '{m['label']}' under {parent} ({rel})")
        elif op == "return" and m.get("target") in tree.nodes and m["target"] != tree.current:
            tree.visit(m["target"], t)
            log.append(f"return {m['target']}")
        elif op == "aside" and (m.get("label") or "").strip():
            tree.events.append({"t": t, "type": "aside", "node": tree.current, "label": m["label"].strip()})
            log.append(f"aside '{m['label']}'")
        else:
            log.append(f"skipped {m}")
    for r in res.get("renames", []) or []:
        if (isinstance(r, dict) and r.get("id") in tree.nodes and (r.get("label") or "").strip() and r["id"] != "t0"
                and r["label"].strip() != tree.nodes[r["id"]]["label"]):
            tree.nodes[r["id"]]["label"] = r["label"].strip()
            tree.events.append({"t": win[-1]["t"], "type": "relabel", "node": r["id"], "label": r["label"].strip()})
            log.append(f"rename {r['id']} -> '{r['label']}'")
    tree.nodes[tree.current]["last"] = win[-1]["t_end"]
    return log


def event_log(title: str, utts: list[dict], topic_events: list[dict], speakers: dict[str, str]) -> dict:
    duration = max((u["t_end"] for u in utts), default=0)
    events = topic_events + [{"t": u["t"], "type": "utterance", "speaker": u["speaker"], "text": u["text"], "t_end": u["t_end"]} for u in utts]
    events.sort(key=lambda e: (e["t"], e["type"] != "node_create", e["type"] != "visit"))
    return {
        "version": 1,
        "meta": {
            "title": title,
            "duration": duration,
            "speakers": [{"id": k, "name": v, "color": COLORS[i % len(COLORS)]} for i, (k, v) in enumerate(speakers.items())],
        },
        "events": events,
    }
