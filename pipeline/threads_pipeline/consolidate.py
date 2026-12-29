"""Second pass: review the whole conversation at once, from a compact digest.

The minute-by-minute pass sees one minute at a time, so it misses:
- Recurring threads: a subject that keeps coming back in one-liners between
  other talk (e.g. "moving: the lease, packing, the new job").
  Built from the per-minute *side mentions*; becomes its own topic that the
  conversation hops to at each mention.
- Groups: a run of small topics that are parts of one bigger activity
  (e.g. items while clearing out a garage). Moved under one parent topic.

Input is the topic list plus one line per minute (what it was about + side
mentions), not the raw transcript: ~10x fewer tokens, and the whole talk fits
in one call, which is what makes cross-distance threads visible.
"""

from __future__ import annotations

import json
from pathlib import Path

import sys
import time

from . import progress
from .llm import LLM
from .topics import fmt

_P = json.loads((Path(__file__).with_name("prompts.json")).read_text())["consolidate"]
SYSTEM, SCHEMA = _P["system"], _P["schema"]


def _nodes(events: list[dict]) -> dict[str, dict]:
    return {e["id"]: e for e in events if e["type"] == "node_create"}


def _active_at(events: list[dict], t: float) -> str:
    cur = "t0"
    for e in events:
        if e["type"] == "visit" and e["t"] <= t:
            cur = e["node"]
    return cur


def _ancestors(nodes: dict[str, dict], id: str | None) -> list[str]:
    out = []
    while id:
        out.append(id)
        id = nodes[id]["parent"]
    return out


def _sort(events: list[dict]) -> None:
    events.sort(key=lambda e: (e["t"], e["type"] != "node_create", e["type"] != "visit"))


def apply_themes(events: list[dict], mentions: dict[str, dict], themes: list[dict],
                 hop_min: float = 8.0, merge_gap: float = 30.0) -> tuple[list[dict], list[str]]:
    events = [dict(e) for e in events]
    log = []
    claimed: set[str] = set()
    used_mentions: set[str] = set()
    for th in themes:
        nodes = _nodes(events)
        label = (th.get("label") or "").strip()
        if not label:
            continue
        members = [m for m in dict.fromkeys(th.get("members") or []) if m in nodes and m != "t0" and m not in claimed]
        ms = sorted((mentions[m] for m in dict.fromkeys(th.get("mentions") or []) if m in mentions and m not in used_mentions),
                    key=lambda m: m["t"])
        if len(members) + len(ms) < 2:
            log.append(f"skip '{label}': fewer than 2 pieces")
            continue
        parent = th.get("parent") if th.get("parent") in nodes else "t0"
        if any(m in _ancestors(nodes, parent) for m in members):
            parent = "t0"
        t_new = min([nodes[m]["t"] for m in members] + [m["t"] for m in ms]) - 0.01
        while nodes[parent]["t"] > t_new and parent != "t0":
            parent = nodes[parent]["parent"]
        nid = f"c{sum(1 for i in nodes if i.startswith('c'))}"
        events.append({"t": t_new, "type": "node_create", "id": nid, "parent": parent,
                       "rel": "lateral" if ms else "deepen", "label": label, "specificity": 0.4, "by": None,
                       "summary": th.get("why", "")})
        for e in events:
            if e["type"] == "node_create" and e["id"] in members:
                e["parent"], e["rel"] = nid, "deepen"
        claimed.update(members)
        used_mentions.update(m["id"] for m in ms)
        # Each mention (nearby ones merged) is a short hop over to the thread and back.
        spans: list[list[float]] = []
        for m in ms:
            a, b = m["t"], max(m["t_end"], m["t"] + hop_min)
            if spans and a - spans[-1][1] < merge_gap:
                spans[-1][1] = max(spans[-1][1], b)
            else:
                spans.append([a, b])
        _sort(events)
        for a, b in spans:
            if _active_at(events, a + 0.01) in members:
                continue  # already on a member of this theme
            back = _active_at(events, b)
            events.append({"t": a, "type": "visit", "node": nid})
            if back != nid:
                events.append({"t": b, "type": "visit", "node": back})
            _sort(events)
        log.append(f"theme {nid} '{label}' under {parent}: members {members}, "
                   f"mentions {[m['what'] for m in ms]} -> {len(spans)} hop(s)")
    return events, log


def render_digest(events: list[dict], digest: list[dict], speakers: dict[str, str]) -> str:
    nodes = _nodes(events)
    topics = "\n".join(f"- {n['id']} '{n['label']}' parent={n['parent'] or '-'} started {fmt(n['t'])}"
                       for n in sorted(nodes.values(), key=lambda n: n["t"]))
    lines = []
    for d in digest:
        lines.append(f"{fmt(d['t'])} [{d['topic']}] {d['about']}")
        for m in d["side"]:
            lines.append(f"    side {m['id']} @{fmt(m['t'])} ({speakers.get(m['speaker'], m['speaker'])}): {m['what']}")
    return f"Topics:\n{topics}\n\nMinute by minute:\n" + "\n".join(lines)


def consolidate(events: list[dict], digest: list[dict], utts: list[dict], llm: LLM, speakers: dict[str, str],
                debug: list | None = None, max_chars: int = 40000) -> list[dict]:
    # One call over the whole talk when it fits; otherwise ~equal blocks.
    nblocks = max(1, -(-len(render_digest(events, digest, speakers)) // max_chars))
    size = -(-len(digest) // nblocks)
    mentions = {m["id"]: m for d in digest for m in d["side"]}
    t0 = time.time()
    for bi in range(nblocks):
        part = digest[bi * size:(bi + 1) * size]
        user = render_digest(events, part, speakers)
        res, raw = llm.json(SYSTEM, user, SCHEMA, max_tokens=1000)
        events, log = apply_themes(events, mentions, res.get("themes") or [])
        if debug is not None:
            debug.append({"block": bi, "prompt_chars": len(user), "response": raw, "applied": log})
        progress.report("second pass", bi + 1, nblocks, t0)
    progress.done()
    return events
