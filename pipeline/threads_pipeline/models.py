"""Model locations. Everything is downloaded once into a per-user cache."""

from __future__ import annotations

import tarfile
import urllib.request
from pathlib import Path

from platformdirs import user_cache_dir

CACHE = Path(user_cache_dir("threads"))

SHERPA = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION_URL = f"{SHERPA}/speaker-segmentation-models/sherpa-onnx-pyannote-segmentation-3-0.tar.bz2"
EMBEDDING_URL = f"{SHERPA}/speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx"

# Small instruction-tuned model that runs fine on a laptop CPU.
DEFAULT_LLM = "unsloth/Qwen3-4B-Instruct-2507-GGUF:Qwen3-4B-Instruct-2507-Q4_K_M.gguf"


def _fetch(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url.rsplit('/', 1)[-1]} …")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.rename(dest)
    return dest


def segmentation_model() -> Path:
    d = CACHE / "sherpa"
    model = d / "sherpa-onnx-pyannote-segmentation-3-0" / "model.onnx"
    if not model.exists():
        archive = _fetch(SEGMENTATION_URL, d / "segmentation.tar.bz2")
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(d, filter="data")
            except TypeError:  # Python without extraction filters
                tf.extractall(d)
    return model


def embedding_model() -> Path:
    return _fetch(EMBEDDING_URL, CACHE / "sherpa" / EMBEDDING_URL.rsplit("/", 1)[-1])


def llm_file(spec: str) -> Path:
    """`spec` is a local .gguf path or `hf_repo:filename`."""
    p = Path(spec).expanduser()
    if p.suffix == ".gguf" and p.exists():
        return p
    from huggingface_hub import hf_hub_download

    repo, _, filename = spec.partition(":")
    print(f"  fetching {filename} from {repo} (cached after the first run) …")
    return Path(hf_hub_download(repo, filename))
