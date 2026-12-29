import hashlib
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

if __package__:
    from . import stage
else:
    import stage


class StageTest(unittest.TestCase):
    def test_pins_and_offline_default(self):
        with TemporaryDirectory(dir="runs") as directory:
            root = Path(directory)
            data = {"data": (3, hashlib.sha256(b"cat").hexdigest())}
            model = {"weight": (3, hashlib.sha1(b"blob 3\0dog").hexdigest())}

            def download(url, timeout):
                response = BytesIO(b"cat" if url.endswith("data") else b"dog")
                response.url = url
                return response

            with patch.object(stage, "DATA", data), patch.object(stage, "MODEL", model), \
                    patch.object(stage.urllib.request, "urlopen", side_effect=download) as get:
                with self.assertRaises(FileNotFoundError):
                    stage.stage(root, False)
                get.assert_not_called()
                stage.stage(root, True)
                stage.stage(root, False)
                self.assertEqual(get.call_count, 2)
                (root / "model/weight").write_bytes(b"CAT")
                with self.assertRaisesRegex(ValueError, "digest"):
                    stage.stage(root, True)
                self.assertEqual(get.call_count, 2)
