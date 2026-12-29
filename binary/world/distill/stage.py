"""Explicit, opt-in staging. No teacher process has network dependencies."""
import argparse
import hashlib
from pathlib import Path
import shutil
import urllib.request

if __package__:
    from .teacher import REVISION
else:
    from teacher import REVISION

HF = "https://huggingface.co/Qwen/Qwen3-8B/resolve/" + REVISION + "/"
SQUAD = "https://rajpurkar.github.io/SQuAD-explorer/dataset/"
# File size and Git blob id, or SHA-256 for LFS objects.
# Source https://huggingface.co/api/models/Qwen/Qwen3-8B/tree/main
MODEL = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "README.md": (16660, "ecc3ebd0849aa08d9484bd911dddfd5261b10d30"),
    "config.json": (728, "d46195ac87f837ad233d02b2f80f148bf7c005e0"),
    "generation_config.json": (239, "20a8a9156fc8c3f25295ca067f61fdf120d517c5"),
    "merges.txt": (1671853, "31349551d90c7606f325fe0f11bbb8bd5fa0d7c7"),
    "model-00001-of-00005.safetensors": (3996250744, "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f"),
    "model-00002-of-00005.safetensors": (3993160032, "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282"),
    "model-00003-of-00005.safetensors": (3959604768, "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836"),
    "model-00004-of-00005.safetensors": (3187841392, "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a"),
    "model-00005-of-00005.safetensors": (1244659840, "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff"),
    "model.safetensors.index.json": (32878, "2b85c00f1b118961cd7a477e2bba0fe197a4ce1a"),
    "tokenizer.json": (11422654, "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"),
    "tokenizer_config.json": (9732, "417d038a63fa3de29cfde265caedae14d1a58d92"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
}
# github.com/tensorflow/datasets/blob/master/tensorflow_datasets/datasets/squad/checksums.tsv
DATA = {
    "train-v2.0.json": (42123633, "68dcfbb971bd3e96d5b46c7177b16c1a4e7d4bdef19fb204502738552dede002"),
    "dev-v2.0.json": (4370528, "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"),
}


def verify(path, n, expected):
    if path.stat().st_size != n:
        raise ValueError(f"unexpected size for {path.name}")
    blob = len(expected) == 40
    h = hashlib.sha1(f"blob {n}\0".encode()) if blob else hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 << 20):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f"digest mismatch for {path.name}")


def stage(out, network):
    root = (Path.cwd() / "runs").resolve()
    if root not in out.resolve().parents or Path.cwd() not in root.parents:
        raise ValueError("stage only in this checkout under runs/")
    for prefix, base, files in [("model", HF, MODEL), ("data", SQUAD, DATA)]:
        dest = out / prefix
        if dest.is_symlink():
            raise ValueError("use a dedicated local directory")
        if network:
            dest.mkdir(exist_ok=True, parents=True)
        if set(p.name for p in dest.iterdir()) - set(files):
            raise ValueError(f"unexpected files in {dest}")
        for name, (size, digest) in files.items():
            path = dest / name
            if path.is_symlink():
                raise ValueError("symlink in input directory")
            if path.exists() or not network:
                verify(path, size, digest)
            else:
                if shutil.disk_usage(dest).free < size + (3 << 30):
                    raise ValueError("insufficient free space")
                temp = path.with_suffix(path.suffix + ".part")
                with urllib.request.urlopen(base + name, timeout=120) as response:
                    if not response.url.startswith("https://"):
                        raise ValueError("unexpected redirect")
                    with temp.open("xb") as stream:
                        while chunk := response.read(4 << 20):
                            if stream.tell() + len(chunk) > size:
                                raise ValueError("oversized download")
                            stream.write(chunk)
                verify(temp, size, digest)
                temp.replace(path)
            print("verified", name, size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="requires local approval")
    args = parser.parse_args()
    stage(args.out, args.download)
