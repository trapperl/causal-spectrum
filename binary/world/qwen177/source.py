"""Job 177. Only download() contacts the Hub. One verified, immutable BF16 source."""

import hashlib
import json
import re
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

MODEL = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
TENSOR_BYTES = 65_524_246_528
LIMIT = 100_000_000_000
HUB = "https://huggingface.co"
INDEX = "model.safetensors.index.json"
SHARDS = tuple(f"model-{i:05d}-of-00017.safetensors" for i in range(1, 18))
FILES = ("README.md", "LICENSE", "config.json", INDEX, "tokenizer_config.json",
         "tokenizer.json", "merges.txt", "vocab.json", "generation_config.json") + SHARDS
CONFIG = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"], hidden_size=5120,
              num_hidden_layers=64, intermediate_size=25600, num_attention_heads=64,
              num_key_value_heads=8, head_dim=128, hidden_act="silu", rms_norm_eps=1e-6,
              rope_theta=1000000, rope_scaling=None, use_sliding_window=False,
              torch_dtype="bfloat16", tie_word_embeddings=False, attention_bias=False,
              vocab_size=151936)
LAYER = {
    "input_layernorm.weight": (5120,),
    "post_attention_layernorm.weight": (5120,),
    "self_attn.q_norm.weight": (128,),
    "self_attn.k_norm.weight": (128,),
    "self_attn.q_proj.weight": (8192, 5120),
    "self_attn.k_proj.weight": (1024, 5120),
    "self_attn.v_proj.weight": (1024, 5120),
    "self_attn.o_proj.weight": (5120, 8192),
    "mlp.gate_proj.weight": (25600, 5120),
    "mlp.up_proj.weight": (25600, 5120),
    "mlp.down_proj.weight": (5120, 25600),
}
SHAPES = {f"model.layers.{i}.{k}": s for i in range(64) for k, s in LAYER.items()}
SHAPES.update({"model.embed_tokens.weight": (151936, 5120), "model.norm.weight": (5120,),
               "lm_head.weight": (151936, 5120)})


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def reserve(root, extra_bytes=0):
    """Bound logical disk usage across this entire private job, including partial writes."""
    root = Path(root)
    _require(root.is_dir() and isinstance(extra_bytes, int) and extra_bytes >= 0, "invalid reserve")

    def usage(p):
        _require(not p.is_symlink() and not getattr(p, "is_junction", lambda: False)(),
                 "links in job directory")
        if p.is_dir():
            return sum(usage(c) for c in p.iterdir())
        _require(p.is_file(), "non-file in job directory")
        return p.stat().st_size

    used = usage(root)
    _require(used + extra_bytes <= LIMIT and shutil.disk_usage(root).free >= extra_bytes,
             "177 disk limit or free space")
    return used


def _manifest(m):
    _require(m["revision"] == REVISION and m["model"] == MODEL and set(m["files"]) == set(FILES),
             "wrong source manifest")
    files = m["files"]
    for name, (size, digest) in files.items():
        max_size = 4_100_000_000 if name in SHARDS else 16_000_000
        _require(type(size) is int and 0 < size <= max_size, "file size outside pin")
        lengths = (64,) if name in SHARDS else (40, 64)
        _require(len(digest) in lengths and re.fullmatch("[a-f0-9]+", digest), "bad Hub digest")
    _require(TENSOR_BYTES < sum(files[n][0] for n in SHARDS) < TENSOR_BYTES + 2_000_000,
             "wrong shard total")
    return files


def _hub_manifest():
    from huggingface_hub import HfApi
    info = HfApi(endpoint=HUB, token=False).model_info(
        MODEL, revision=REVISION, files_metadata=True, timeout=60)
    files = {f.rfilename: [f.size, f.lfs.sha256 if f.lfs else f.blob_id]
             for f in info.siblings if f.rfilename in FILES}
    return dict(model=info.id, revision=info.sha, files=files)


def _verify(stream, spec, check, out=None):
    # LFS hashes the file. Ordinary Git blobs include the header.
    size, digest = spec
    h = (hashlib.sha256() if len(digest) == 64 else
         hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False))
    remaining = size
    while remaining:
        check()
        chunk = stream.read(min(8 << 20, remaining))
        _require(chunk, "short source file")
        remaining -= len(chunk)
        h.update(chunk)
        if out is not None:
            out.write(chunk)
    _require(not stream.read(1) and h.hexdigest() == digest, "source integrity failure")


def _license(path):
    card = (path / "README.md").read_text(encoding="utf-8").split("---", 2)
    license_text = (path / "LICENSE").read_text(encoding="utf-8")
    _require(len(card) == 3 and not card[0].strip() and "license: apache-2.0" in card[1].splitlines()
             and re.match(r"\s*Apache License\s+Version 2\.0, January 2004", license_text),
             "Apache-2.0 not confirmed at pin")


def _metadata(path):
    _license(path)
    cfg = json.loads((path / "config.json").read_bytes())
    _require(all(cfg[k] == v for k, v in CONFIG.items()), "unexpected Qwen configuration")
    index = json.loads((path / INDEX).read_bytes())
    mapping = index["weight_map"]
    _require(index["metadata"]["total_size"] == TENSOR_BYTES and mapping.keys() == SHAPES.keys()
             and set(mapping.values()) == set(SHARDS), "wrong tensor index")
    return cfg, mapping


def _stage(dest, write):
    # A hard stop may leave this job's partial file. Count it against quota,
    # never consume it and never overwrite it on a later retry.
    f = NamedTemporaryFile(dir=dest.parent, suffix=".part", delete=False)
    tmp = Path(f.name)
    try:
        with f:
            write(f)
        tmp.rename(dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def download(root, check=lambda: None):
    """Fetch one allowlisted file at a time. Retry revalidates all completed files."""
    root = Path(root)
    reserve(root)
    check()
    manifest = _hub_manifest()
    files = _manifest(manifest)
    path = root / "source"
    path.mkdir(exist_ok=True)
    receipt = path / "manifest.json"
    data = json.dumps(manifest, sort_keys=True).encode()
    if receipt.exists():
        _require(receipt.read_bytes() == data, "source manifest changed")
    reserve(root, sum(files[n][0] for n in FILES if not (path / n).exists()) + len(data))
    for name in FILES:
        if name == "config.json":
            _license(path)
        if name == SHARDS[0]:
            _metadata(path)
        dest = path / name
        if dest.exists():
            with dest.open("rb") as f:
                _verify(f, files[name], check)
            continue
        check()
        reserve(root, files[name][0])
        # Direct anonymous HTTPS avoids a second Hub cache and Xet staging.
        with urlopen(f"{HUB}/{MODEL}/resolve/{REVISION}/{name}", timeout=90) as response:
            _stage(dest, lambda f: _verify(response, files[name], check, f))
    if not receipt.exists():
        reserve(root, len(data))
        _stage(receipt, lambda f: f.write(data))
    return reserve(root)


class Source:
    """Check the local source once at startup. Never instantiate a full model."""

    def __init__(self, root, check=lambda: None):
        from safetensors import safe_open
        reserve(root)
        self.path = Path(root) / "source"
        _require(all(p.name in FILES or p.name == "manifest.json" or p.suffix == ".part"
                     for p in self.path.iterdir()), "unexpected file in source directory")
        files = _manifest(json.loads((self.path / "manifest.json").read_bytes()))
        for name in FILES:
            with (self.path / name).open("rb") as f:
                _verify(f, files[name], check)
        self.config, self.mapping = _metadata(self.path)
        for shard in SHARDS:
            check()
            keys = {k for k, v in self.mapping.items() if v == shard}
            with safe_open(str(self.path / shard), framework="pt", device="cpu") as f:
                _require(set(f.keys()) == keys, "shard keys disagree with index")
                for k in keys:
                    view = f.get_slice(k)
                    _require(view.get_dtype() == "BF16" and tuple(view.get_shape()) == SHAPES[k],
                             "wrong tensor shape or dtype")

    def get(self, key, device="cpu"):
        from safetensors import safe_open
        with safe_open(str(self.path / self.mapping[key]), framework="pt", device="cpu") as f:
            return f.get_tensor(key).to(device)

    def layer(self, i, device="cpu"):
        return {k: self.get(f"model.layers.{i}.{k}", device) for k in LAYER}
