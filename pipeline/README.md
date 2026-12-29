# threads pipeline

Recorded conversation → transcript → who said what → topic tree, all on your
own machine. Nothing is uploaded; the only network traffic is downloading the
models once (into `~/.cache/threads` and the Hugging Face cache).

| Stage | Tool | Notes |
|---|---|---|
| decode | PyAV (bundled ffmpeg) | any audio/video file; no system ffmpeg needed |
| speech → text | faster-whisper | CPU or NVIDIA GPU; `--whisper` picks the model |
| who's talking | sherpa-onnx (pyannote segmentation + WeSpeaker embeddings) | no torch, no Hugging Face login |
| topic tree | small local LLM via llama.cpp (Qwen3-4B-Instruct, Q4) | or any OpenAI-compatible local server |

## Install

Python 3.10+ and a C++ compiler (for the in-process LLM runtime).
macOS: `xcode-select --install`. Ubuntu: `sudo apt install build-essential cmake`.

```sh
# recommended: isolated CLI install
pipx install './pipeline[llm]'        # or: uv tool install './pipeline[llm]'

# or a plain venv
python3 -m venv .venv && .venv/bin/pip install './pipeline[llm]'
```

On Apple Silicon, llama.cpp builds with Metal automatically. With an NVIDIA GPU,
install with `CMAKE_ARGS="-DGGML_CUDA=on"` to run the LLM on it.

No compiler, or you already run Ollama / LM Studio? Skip the `[llm]` extra and
point at the server instead:

```sh
pipx install ./pipeline
ollama pull qwen3:4b
threads process talk.mp3 --llm-url http://localhost:11434/v1 --llm-name qwen3:4b
```

Optional: `threads models` downloads everything up front (e.g. before going offline).

## Use

```sh
# try a slice first: the first 15 minutes
threads process talk.mp3 --duration 15:00 --names "Nate,Sam" --viewer ../viewer

# a slice from the middle
threads process talk.mp3 --start 1:00:00 --duration 20:00

# the whole thing
threads process talk.mp3 --names "Nate,Sam" --viewer ../viewer
```

`--viewer` copies the result into `viewer/public/data/private/` (git-ignored);
it then shows up at the top of the viewer's conversation list, marked ●.

Every stage is cached in the work dir (`./threads-out/<name>/`):
`transcript.json`, `speakers.json`, `utterances.json`, `topics_debug.jsonl`
(the raw LLM responses, for tuning), and `<name>.threads.json`. Re-running
skips finished stages; use `--redo topics` to retune only the topic pass.

Useful knobs: `--speakers 0` estimates the number of speakers,
`--whisper medium.en` for better transcripts (slower), `--window 90` for fewer,
larger LLM calls.

## Speed (CPU only)

Measured on 15 min of a real recording, Intel Core Ultra 7 155U laptop:

| Stage | time per 15 min of audio |
|---|---|
| transcribe (small.en, beam 1) | ~6.5 min |
| speakers, fast mode (default) | seconds |
| speakers, `--speaker-mode full` | ~6.5 min |
| topics (Qwen3-4B Q4, 60 s windows) | ~15-22 min (slower when the CPU throttles) |

An i5-9500T homelab is in the same class: plan on ~1.5-2x the recording length.
`--whisper base.en` roughly halves transcription time; the topic step dominates.
`--second-pass` (experimental) adds a whole-conversation review; with 4B models it
mostly hurt, see DESIGN.md.
