import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from preprocess.DOTA import fetch


class FetchTest(unittest.TestCase):
    def test_refuse_existing_output_before_download(self):
        with tempfile.TemporaryDirectory() as output, patch.object(fetch, "urlopen") as request:
            with self.assertRaises(FileExistsError):
                fetch.fetch(Path(output), sample=True)
            request.assert_not_called()

    def test_sample_rejects_full_response_and_bad_checksum(self):
        for status, error in ((200, "ignored range"), (206, "SHA-256")):
            response = io.BytesIO(b"wrong")
            response.status = status
            target = io.BytesIO()
            with patch.object(fetch, "urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, error):
                    fetch.download("test", target, hashlib.sha256(b"expected").hexdigest(), True)
            if status == 200:
                self.assertEqual(target.tell(), 0)

    def test_only_regular_scene_files_in_requested_split(self):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w:gz") as archive:
            for name in ("../P0002.png", "train/images/../P0003.png", "val/images/P0004.png",
                         "train/images/P0000.png"):
                archive.addfile(tarfile.TarInfo(name))
            link = tarfile.TarInfo("train/images/P0001.png")
            link.type = tarfile.SYMTYPE
            link.linkname = "../P0002.png"
            archive.addfile(link)
        stream.seek(0)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "output"
            directory.mkdir()
            fetch.unpack(stream, directory, "train", images=True, selected=None)
            self.assertEqual(list(directory.iterdir()), [directory / "P0000.png"])
            self.assertFalse((directory.parent / "P0002.png").exists())
