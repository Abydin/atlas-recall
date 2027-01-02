"""Synthetic tests; no network, real credentials, or publication."""
import hashlib
import io
import pathlib
import tarfile
import tempfile
import unittest
import zipfile
from unittest.mock import patch

import verify_release as v


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = pathlib.Path(self.temp.name)
        self.version = "1.2.3"
        self.wheel = "atlas_recall-1.2.3-py3-none-any.whl"
        self.sdist = "atlas_recall-1.2.3.tar.gz"
        meta = b"Metadata-Version: 2.4\nName: atlas-recall\nVersion: 1.2.3\n"
        with zipfile.ZipFile(self.path / self.wheel, "w") as z:
            z.writestr("atlas_recall-1.2.3.dist-info/METADATA", meta)
        with tarfile.open(self.path / self.sdist, "w:gz") as tar:
            info = tarfile.TarInfo("atlas_recall-1.2.3/PKG-INFO")
            info.size = len(meta)
            tar.addfile(info, io.BytesIO(meta))
        self.expected = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.path.iterdir()}
        self.release = {"tag_name": "v1.2.3", "draft": False, "prerelease": False,
                        "assets": [{"name": p.name, "size": p.stat().st_size, "state": "uploaded",
                                    "digest": "sha256:" + self.expected[p.name]} for p in self.path.iterdir()]}

    def test_valid(self):
        v.validate_release(self.release, "v1.2.3", self.expected)
        v.validate_files(self.path, self.expected, self.version)

    def test_reject_unreviewed(self):
        bad = dict(self.expected, **{self.wheel: "0" * 64})
        for fn in [lambda: v.validate_files(self.path, bad, self.version),
                   lambda: v.validate_release(self.release, "v1.2.3", bad),
                   lambda: v.validate_files(self.path, self.expected, "1.0.0"),
                   lambda: v.validate_release(dict(self.release, draft=True), "v1.2.3", self.expected),
                   lambda: v.validate_release(dict(self.release, assets=self.release["assets"] * 2), "v1.2.3", self.expected),
                   lambda: v.parameters("v1.2.3;exec", "0" * 40, "0" * 64, "0" * 64)]:
            with self.assertRaises(ValueError):
                fn()

    def test_annotated_tag_resolution(self):
        with patch.object(v, "gh_json", side_effect=[
            {"object": {"type": "tag", "sha": "0" * 40}},
            {"object": {"type": "commit", "sha": "1" * 40}},
        ]):
            self.assertEqual(v.tag_commit("v1.2.3"), "1" * 40)


if __name__ == "__main__":
    unittest.main()
