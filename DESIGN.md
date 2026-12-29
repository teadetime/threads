# threads: design notes

## Constraints (decided)

- **One conversation, usually two people going back and forth.** A single path through the tree, one cursor.
  If the group splits into side conversations, that's out of scope.
- **Local only.** Audio, transcripts and event logs stay on the machine.
  Only model weights are downloaded (once).
- Viewer first, tuned on fake logs. The pipeline comes after the look is right.

## Two structures

1. **Topic tree**: parent = *what we were on when this came up* (derivation,
   not taxonomy). One parent per topic. This drives the layout.
2. **Path**: the time-ordered walk through the tree. This is the "thread".

Plus **associations**: sparse, dashed, max ~2 per topic, never affect layout.
Plus **asides**: <45 s interruptions ("ordering food"), drawn as beads, not topics.

## Trains of thought (chains)

Each new topic is created by one of two moves (the LLM's op):
- `deepen`: going further into the current idea.
- `lateral`: a tangent / new direction that came out of it.

A topic's **first deepening child continues its chain** (the next dot on the
same branch, like the next commit). Every other child (a lateral move, or a
return to an earlier dot followed by a new direction) **starts a new chain**
that branches off that dot. Chains get their own color; they are the "trains
of thought" the viewer is built to show.

Space carries no clock time. The only rule is structural: a child sits after its
parent along its branch. Time is shown by the orb walking the branches (with a
fading comet trail), the tree growing as you scrub, and the mini-map, which has
one lane per train of thought.

`specificity` (0 broad … 1 minutiae) is still recorded per topic; it is used to
guess deepen vs lateral when `rel` is missing.

## Event log (`.threads.json`)

```jsonc
{ "version": 1,
  "meta": { "title": "...", "duration": 774, "speakers": [{ "id": "sam", "name": "Sam", "color": "#fca5a5" }] },
  "events": [
    { "t": 0,   "type": "node_create", "id": "work", "parent": "root", "rel": "deepen", "label": "Work", "specificity": 0.15, "by": "jess", "summary": "" },
    { "t": 0,   "type": "visit", "node": "work" },
    { "t": 0,   "type": "utterance", "speaker": "jess", "text": "...", "t_end": 9.4 },
    { "t": 300, "type": "relabel", "node": "sam_internship", "label": "Sam's startup internship" },
    { "t": 410, "type": "assoc", "a": "manager", "b": "work", "why": "...", "weight": 0.7 },
    { "t": 420, "type": "aside", "node": "manager", "label": "Ordering food" }
  ] }
```

State at time `t` = fold of events with `e.t <= t`. Saving, replay, scrubbing
and a future live mode are the same thing. Not yet modeled: `reparent`,
`merge`, `correction` (manual fixes), and the processing-time vs conversation-time
split for live mode.

## Layouts

| Layout | Shape | Notes |
|---|---|---|
| River  | sideways git graph in 3D | each chain is a straight lane; new branches S-curve into the nearest free lane (y first, then z). "flat 2D" disables z. |
| Canopy | organic 3D tree | chains are gently up-curving branches; lateral branches splay wider (72°) than deeper offshoots (50°); each branch picks the emptiest direction; twigs shorten per generation. |

Removed after review: the time-as-an-axis layouts (Loom, Tunnel, Strata, timed River).
Known issue: at ~100 topics Canopy gets crowded near the trunk.

## Local pipeline (planned, not built)

```
mic ─► VAD ─► faster-whisper / whisper.cpp ─► utterances
            └► pyannote (local) speaker embeddings ─► speaker ids
utterances ─► every ~15 s: local LLM (llama.cpp / Ollama, ~8–14B)
              in:  active stack + recent nodes + top-k similar nodes (local embeddings)
              out: { op: CONTINUE|DEEPEN|LATERAL|RETURN|ASIDE, target, label, specificity, assoc[] }
           ─► event log ─► WebSocket ─► same viewer
end of session ─► consolidation pass (bigger local model, whole transcript): merge, reparent, relabel
```

Open questions:
- Is a local 8B model good enough at RETURN detection? Build a small
  hand-labeled set (2–3 real conversations, with everyone's consent) to measure.
- Speaker diarization from one mic in a noisy room; per-phone mics would fix it
  but adds clock sync and keeps everything on a LAN.
- Live layout stability: the viewer currently lays out using the *final* tree
  (hindsight). In live mode new topics will force slice reallocation, which needs
  reserved slack + animation.
- Consent / "off the record" button / deleting a branch deletes its transcript.

## Pipeline decisions (2026-12-28, from a first real test recording)

- **Speakers: "fast" mode by default.** Cut the transcript at pauses into 1-6 s
  pieces, one voice embedding each (WeSpeaker ResNet34 in Python, WavLM-base-sv
  in the browser), cosine k-means into N speakers. Seconds instead of ~0.45x real
  time for sliding-window diarization; matched it on a 15 min test
  recording and split one extra reply correctly. `--speaker-mode full` keeps the
  pyannote-style path.
- **Per-minute topic pass** asks for `about` + `fits_current` before any move;
  without that, the 4B model stopped noticing topic changes after a few minutes.
  It also records `side` mentions (one-liners that aren't the main subject).
- **Second pass is opt-in (`--second-pass`).** Tried twice with Qwen3-4B: on the
  raw transcript (13 min / 15 min of audio) and on a compact digest (7 min). Both
  times it grouped by time, not by subject, and made vague umbrellas. Worth
  retrying with an 8B+ model or embedding-based clustering of side mentions.
- **Names matter.** Putting speaker names in the prompt made labels concrete
  ("Selling Sam's car" instead of "Selling a car").
- **Prompts live in `pipeline/threads_pipeline/prompts.json`**, imported by both
  the Python pipeline and the in-browser worker, so the two can't drift.
- **Browser stack:** Mediabunny + WebCodecs (decode, streamed; replaced GPL ffmpeg.wasm) → transformers.js Whisper
  `whisper-base.en_timestamped` on WebGPU → WavLM x-vectors + the same k-means →
  WebLLM `Qwen3-4B-q4f16_1-MLC` with JSON-schema output. Same core logic as
  Python, ported in `viewer/src/browser/core.js` and checked against Python output.

## Browser engines (2026-12-28)

- WebLLM on Intel Meteor Lake + Linux (i915) hangs the GPU on realistic prompts (the
  driver resets jobs it can't preempt): garbage tokens, "grammar matcher rejected",
  then device lost. Short prompts pass, so a toy self-test is useless; instead every
  GPU call in auto mode has a 2-minute limit, and any of those symptoms switches to
  the CPU for the rest of the job (the tree so far is kept). The GPU id is remembered.
- CPU topic engine: wllama (llama.cpp wasm) with Qwen3-1.7B Q4_0, JSON-schema output,
  enable_thinking off via chat_template_kwargs. Multithreaded thanks to
  coi-serviceworker; ~100 s per minute of audio, not faster with 14 threads than 4
  (memory-bound).
- Software WebGPU adapters (SwiftShader etc.) count as no GPU.
