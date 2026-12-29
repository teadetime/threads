# threads

Record a conversation, then explore it as a 3D tree of trains of thought, with a
glowing orb walking the branches as the conversation moves. Everything runs on
hardware you control: nothing about a conversation is uploaded to anyone else.

## Use it

Open the viewer, click "+ New", pick a recording (any audio or video file), and
add the names of the people talking. The recording is decoded and processed inside the browser tab:
transcription (Whisper), who-said-what (speaker embeddings), and topic tracking
(a 4B language model on WebGPU). Only model weights are downloaded (from Hugging
Face). Results are saved in the browser (IndexedDB) and never uploaded.

- Fastest with WebGPU (Chrome/Edge on Mac or Windows). Without a usable GPU, everything
  runs on the CPU instead: it works anywhere, just more slowly.
- Topic model: "Automatic" uses the GPU and switches to the CPU by itself if the GPU
  can't handle it (some integrated GPUs on Linux hang or return garbage); a GPU that
  failed is remembered. Pick GPU/CPU and model size under "+ New" → Advanced.
- First use downloads ~1.5-2.7 GB of models, cached per site, so later runs start right
  away. Clearing the site's data removes them.
- Keep the tab open while it runs. Measured on a 2-minute slice (Core Ultra 7 155U laptop):
  transcription ~5x real time on its iGPU or ~2x on CPU; topics ~100 s per minute of
  audio on CPU (so a 3 h talk is an overnight job). GPU topic speed not measured yet:
  this laptop's GPU can't run the topic model.

### Hosted

Every push to `main` rebuilds the viewer and publishes it to GitHub Pages
(`.github/workflows/pages.yml`): https://teadetime.github.io/threads/. It's the
same static site as below; recordings are processed in the visitor's browser.

### Viewer only

`cd viewer && npm install && npm run dev`, then drop a `.threads.json` onto the page.
`npm run build` produces a static site (`viewer/dist`) you can host anywhere;
conversations processed or opened in it stay in the visitor's browser.

## Advanced

### Homelab server (docker compose)

For long recordings, slow devices, or friends uploading from a phone: run the
pipeline on your own Linux box (CPU is fine). In the viewer it shows up under
"+ New" → Advanced → "my homelab server" when the page is opened from that server.

```sh
git clone <this repo> threads && cd threads
docker compose up -d --build          # first build compiles llama.cpp: ~10-20 min
# open http://<homelab>:8080  ->  "+ New"  ->  Advanced  ->  my homelab server
```

- First start downloads ~3 GB of models into `./threads-models` (once).
- Uploads and results live in `./threads-data`. That folder is private: back it up, don't share it.
- Jobs run one at a time and survive restarts (finished stages are cached).
- Put `THREADS_USER` / `THREADS_PASSWORD` in a `.env` file next to `docker-compose.yml` to
  require a login (recommended: Docker's published ports skip the host firewall).
- Without a login the server only answers at `localhost` or its IP address, so a web page
  you visit can't reach it through a borrowed domain name. Add other names you use for it
  to `THREADS_HOSTS` (comma-separated).
  Expose it to friends over Tailscale / your VPN, not the open internet.
- Speed on an i5-9500T-class CPU: expect roughly 1.5-2x the recording length
  (a 3 h conversation is an overnight job).

### Library-only server

A server that stores conversations and serves the viewer but runs no models: you
process on your own devices (in the browser, or `threads process` on a laptop) and
send it only the finished result (transcript, speakers, topics; never the recording).

```sh
printf 'THREADS_USER=me\nTHREADS_PASSWORD=%s\n' "$(openssl rand -base64 24)" > .env
docker compose -f docker-compose.library.yml up -d --build    # 127.0.0.1:8080
```

- In the viewer opened from that server, "+ New" saves results there ("Save the result
  to my server"); conversations already in a browser get an "upload to my server" button.
- From a laptop: `threads process talk.mp3 --upload http://<server>:8080`, or
  `threads upload *.threads.json --server …` (login from `THREADS_USER` /
  `THREADS_PASSWORD`, or a prompt).
- It refuses to start without a login. Keep it on your own network or VPN: these are
  transcripts of private conversations.

### CLI

`threads process recording.mp3 --names "Sam, Me"` runs the same pipeline from a
terminal; see `pipeline/README.md` for install and options (`--start/--duration`,
`--second-pass`, an Ollama/LM Studio URL instead of the built-in model, ...).

## Layout

- `viewer/`: the three.js viewer, library, upload UI, and the in-browser pipeline (`src/browser/`)
- `pipeline/`: Python package (`threads process`, `threads serve`), see `pipeline/README.md`
- `pipeline/threads_pipeline/prompts.json`: the LLM prompts, shared by Python and the browser
- `DESIGN.md`: decisions and open questions

## License

Source-available, **not** open source: [PolyForm Noncommercial 1.0.0](LICENSE).
You may use, study, and modify threads for personal and other noncommercial
purposes. Commercial use (selling it, offering it as a paid service, using it
inside a business) needs a separate license from the author.
Third-party components and models keep their own licenses: see `THIRD_PARTY.md`.
