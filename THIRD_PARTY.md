# Third-party software and models

threads itself is licensed under the PolyForm Noncommercial License 1.0.0
(see `LICENSE`). It builds on the open-source projects and models below, each
under its own license. Those licenses apply to those components, not to threads.

## Libraries

| Component | Used for | License |
|---|---|---|
| three.js | 3D viewer | MIT |
| Vite | build tool | MIT |
| transformers.js (`@huggingface/transformers`) | Whisper + WavLM in the browser | Apache-2.0 |
| Mediabunny | reading audio/video files in the browser (decoding is the browser's own WebCodecs) | MPL-2.0, unmodified, source: https://github.com/Vanilagy/mediabunny |
| wllama (`@wllama/wllama`, llama.cpp in WebAssembly) | topic model on the CPU in the browser | MIT |
| coi-serviceworker | cross-origin isolation on static hosts (multithreaded wasm) | MIT |
| ONNX Runtime Web | model runtime in the browser | MIT |
| WebLLM (`@mlc-ai/web-llm`) | topic model in the browser | Apache-2.0 |
| faster-whisper, CTranslate2 | transcription (server/CLI) | MIT |
| sherpa-onnx | speaker embeddings (server/CLI) | Apache-2.0 |
| PyAV (bundles FFmpeg libraries) | audio decoding (server/CLI) | BSD-3-Clause; FFmpeg under LGPL |
| llama-cpp-python, llama.cpp | topic model (server/CLI) | MIT |
| FastAPI, Uvicorn | homelab server | MIT, BSD-3-Clause |

## Models (downloaded at run time, not included in this repository)

| Model | Used for | License |
|---|---|---|
| OpenAI Whisper (`whisper-base.en`, `small.en`; ONNX and CTranslate2 conversions) | transcription | MIT / Apache-2.0 |
| Qwen3-4B-Instruct-2507, Qwen3-4B, Qwen3-1.7B (Qwen team; GGUF and MLC conversions) | topics | Apache-2.0 |
| pyannote segmentation 3.0 | speaker segmentation (`--speaker-mode full`) | MIT |
| WeSpeaker ResNet34-LM (VoxCeleb) | speaker embeddings (server/CLI) | CC-BY-4.0, by the WeSpeaker team |
| Microsoft WavLM Base Plus SV (`microsoft/wavlm-base-plus-sv`) | speaker embeddings (browser) | no license stated on the model card |
