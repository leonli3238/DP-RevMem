"""Pinned public inputs. Only the explicit download command uses the network."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

USERS = ("user_a", "user_b", "user_c", "user_d")
MODELS = {
    "deepseek": "deepseek_deepseek-v4-flash",
    "qwen": "qwen_qwen3.8-27b",
    "openai": "openai_gpt-5.6-sol",
    "tencent": "tencent_hy4-preview",
}
CONDITION = "simple_rag"
TRACE_REV = "8512718161b8d7119221ee537a66efcebc15fb7c"
TRACE_URL = f"https://huggingface.co/datasets/mempabench/mempabench-traces/resolve/{TRACE_REV}"
MANIFEST_HASH = "191cd70b1d49b0004551c315ed70b2b021c9935c1baa07608200478e911ba393"
INDEX_HASH = "23f4a5097133c007fdab9074ba4c9cf904c8b5d0b7257742b88e9323ca3b4ed1"
ENCODER_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_URL = f"https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/{ENCODER_REV}"
ENCODER_FILES = {
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "onnx/model.onnx": "6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452",
}
NLI_MODEL = "MoritzLaurer/deberta-v3-xsmall-zeroshot-v1.1-all-33"
NLI_REV = "262ae02f29173eec1c250f90804dc7edc677dcff"
NLI_FILES = {
    "tokenizer.json": "05402ffae6dd382a8491b1d29bfc139bec5d332662e86a026f433ce54c25c202",
    "onnx/model_quantized.onnx": "1fbf78872ceab4e8003eaa0696896008c019d5a239be734c5d6230f312ad480e",
}
READER_MODEL = "onnx-community/Qwen2.5-0.5B-Instruct"
READER_REV = "22942cb7d7ba4cc81bb4673549ca4d4614469b5e"
READER_FILES = {
    "tokenizer.json": "a8506e7111b80c6d8635951a02eab0f4e1a8e4e5772da83846579e97b16f61bf",
    "onnx/model_int8.onnx": "41834041ab1b29eff9fc592f1a29a1844133aea35832ea9fa91682be13016100",
}
FP32_FILES = {
    "tokenizer.json": READER_FILES["tokenizer.json"],
    "onnx/model.onnx": "373b18ccddcf62f765516663f957866ce8a63e885abd1d2878cc464c5f7e25d7",
}
CHECK_MODEL = "onnx-community/Qwen2.5-1.5B-Instruct"
CHECK_REV = "d54957e3af1be04546436e874a60fe386041b244"
CHECK_FILES = {
    "tokenizer.json": READER_FILES["tokenizer.json"],
    "onnx/model_int8.onnx": "ee8364373c6fb35644c67fd8127cbee6c3d98ac889f8bb32ea4ac04a29650787",
}


def trace_name(source: str, user: str) -> str:
    if user not in USERS:
        raise ValueError(f"Unknown persona: {user}")
    return f"traces/{user}/{MODELS[source]}__{CONDITION}.tar.gz"


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _ensure(path: Path, url: str, expected: str, fetch: bool) -> None:
    if path.is_file() and sha256(path) == expected:
        return
    if not fetch:
        raise ValueError(f"Missing or corrupt input: {path}. Run the download command first.")
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {path}", flush=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as dest:
        tmp = Path(dest.name)
    try:
        with urlopen(url, timeout=90) as response, tmp.open("wb") as dest:
            shutil.copyfileobj(response, dest)
        if sha256(tmp) != expected:
            raise ValueError(f"SHA-256 mismatch: {path}")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def resources(
    root: Path, sources: tuple[str, ...], *, fetch: bool = False, nli: bool = False
) -> dict[str, str]:
    """Download (opt-in) or verify; return the exact input hashes for the report."""
    _ensure(root / "SHA256SUMS", f"{TRACE_URL}/SHA256SUMS", MANIFEST_HASH, fetch)
    checksums = {}
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        checksums[name] = digest
    _ensure(root / "index.parquet", f"{TRACE_URL}/index.parquet", INDEX_HASH, fetch)
    files = {"SHA256SUMS": MANIFEST_HASH, "index.parquet": INDEX_HASH}
    for source in sources:
        for user in USERS:
            name = trace_name(source, user)
            _ensure(root / name, f"{TRACE_URL}/{name}", checksums[name], fetch)
            files[name] = checksums[name]
    for name, digest in ENCODER_FILES.items():
        _ensure(root / "encoder" / name, f"{ENCODER_URL}/{name}", digest, fetch)
        files[f"encoder/{name}"] = digest
    if nli:
        url = f"https://huggingface.co/{NLI_MODEL}/resolve/{NLI_REV}"
        for name, digest in NLI_FILES.items():
            _ensure(root / "nli" / name, f"{url}/{name}", digest, fetch)
            files[f"nli/{name}"] = digest
    return files


def reader_resources(
    root: Path, *, fetch: bool = False, check: bool = False, fp32: bool = False
) -> dict[str, str]:
    """Keep the optional autoregressive reader out of the label-only experiments."""
    if check and fp32:
        raise ValueError("The full-precision control uses the 0.5B model")
    model, rev, files, folder = (
        (CHECK_MODEL, CHECK_REV, CHECK_FILES, "reader_check")
        if check
        else (READER_MODEL, READER_REV, FP32_FILES if fp32 else READER_FILES, "reader")
    )
    url = f"https://huggingface.co/{model}/resolve/{rev}"
    for name, digest in files.items():
        _ensure(root / folder / name, f"{url}/{name}", digest, fetch)
    return {f"{folder}/{name}": digest for name, digest in files.items()}
