"""Offline CPU checks. Test doubles exercise the source guards without network or weights."""

import hashlib
import io
import json
import math
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from binary.world.qwen177 import source as s


class SourceTest(unittest.TestCase):
    def test_pinned_geometry(self):
        self.assertEqual(707, len(s.SHAPES))
        self.assertEqual(65_524_246_528, s.TENSOR_BYTES)
        self.assertEqual(s.TENSOR_BYTES, 2 * sum(math.prod(v) for v in s.SHAPES.values()))

    def test_quota_includes_staging(self):
        with tempfile.TemporaryDirectory() as root, patch.object(s, "LIMIT", 7):
            path = Path(root) / "source"
            path.mkdir()
            (path / "a.part").write_bytes(b"data")
            self.assertEqual(s.reserve(root, 3), 4)
            with self.assertRaises(ValueError):
                s.reserve(root, 4)

    def test_hash_length_and_content(self):
        spec = [3, hashlib.sha256(b"abc").hexdigest()]
        for body in (b"ab", b"abcd", b"abd"):
            out = io.BytesIO()
            with self.assertRaises(ValueError):
                s._verify(io.BytesIO(body), spec, lambda: None, out)
            self.assertLessEqual(len(out.getvalue()), 3)
        git = hashlib.sha1(b"blob 3\0abc", usedforsecurity=False).hexdigest()
        s._verify(io.BytesIO(b"abc"), (3, git), lambda: None)

    @contextmanager
    def fixture(self):
        # Retain all real keys, shapes and shard names. Use tiny opaque bodies.
        with tempfile.TemporaryDirectory() as root, patch.object(s, "TENSOR_BYTES", 17):
            mapping = {key: s.SHARDS[i % 17] for i, key in enumerate(s.SHAPES)}
            index = dict(metadata=dict(total_size=17), weight_map=mapping)
            bodies = {name: b"ok" for name in s.FILES}
            bodies["README.md"] = b"---\nlicense: apache-2.0\n---\n"
            bodies["LICENSE"] = b" Apache License\n Version 2.0, January 2004\n"
            bodies["config.json"] = json.dumps(s.CONFIG).encode()
            bodies[s.INDEX] = json.dumps(index).encode()

            def manifest():
                specs = {k: [len(v), hashlib.sha256(v).hexdigest()] for k, v in bodies.items()}
                return dict(model=s.MODEL, revision=s.REVISION, files=specs)

            def fetch(url, timeout):
                self.assertTrue(url.startswith(f"{s.HUB}/{s.MODEL}/resolve/{s.REVISION}/"))
                return io.BytesIO(bodies[url.split("/")[-1]])

            with patch.object(s, "_hub_manifest", manifest), patch.object(s, "urlopen", fetch):
                yield Path(root), bodies

    def test_wrong_license_or_path_stops_before_shards(self):
        for name in ("README.md", s.INDEX):
            with self.fixture() as (root, bodies):
                bodies[name] = (b"license: apache-2.0" if name == "README.md" else
                                bodies[name].replace(s.SHARDS[0].encode(), b"../outside", 1))
                with self.assertRaises(ValueError):
                    s.download(root)
                self.assertFalse((root / "source" / s.SHARDS[0]).exists())

    def test_wrong_revision_and_interrupted_transfer(self):
        with self.fixture() as (root, _):
            m = s._hub_manifest()
            m["revision"] = "main"
            with patch.object(s, "_hub_manifest", return_value=m), self.assertRaises(ValueError):
                s.download(root)
            with patch.object(s, "urlopen", return_value=io.BytesIO(b"")), self.assertRaises(ValueError):
                s.download(root)
            self.assertFalse(list((root / "source").iterdir()))
            old = root / "source" / "orphan.part"
            old.write_bytes(b"partial")
            s.download(root)
            self.assertEqual(old.read_bytes(), b"partial")

    def test_recheck_and_layer_read(self):
        with self.fixture() as (root, _):
            used = s.download(root)
            with patch.object(s, "urlopen", side_effect=AssertionError):
                self.assertEqual(used, s.download(root))
            mapping = json.loads((root / "source" / s.INDEX).read_bytes())["weight_map"]
            reads = []

            @contextmanager
            def safe_open(path, framework, device):
                keys = {k for k, v in mapping.items() if v == Path(path).name}

                def tensor(key):
                    self.assertIn(key, keys)
                    reads.append(key)
                    return SimpleNamespace(to=lambda dev: dev)

                def view(key):
                    return SimpleNamespace(get_dtype=lambda: "BF16", get_shape=lambda: s.SHAPES[key])

                yield SimpleNamespace(keys=lambda: keys, get_slice=view, get_tensor=tensor)

            with patch.dict(sys.modules, safetensors=SimpleNamespace(safe_open=safe_open)):
                src = s.Source(root)
                self.assertEqual([], reads)
                self.assertEqual(set(s.LAYER), set(src.layer(7)))
                self.assertEqual([f"model.layers.7.{k}" for k in s.LAYER], reads)
                (src.path / s.SHARDS[0]).write_bytes(b"xx")
                with self.assertRaises(ValueError):
                    s.Source(root)
