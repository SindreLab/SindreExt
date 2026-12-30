"""Test resumable, hash-verified wheel downloads without network access."""
import importlib.util
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("fetch_cuda_wheels", ROOT / "scripts/fetch_cuda_wheels.py")
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)
GOOD = b"the exact upstream wheel"
HASH = sha256(GOOD).hexdigest()
MIRROR = "https://mirror.example/file"
OFFICIAL = "https://upstream.example/file"


class DownloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.target = Path(tmp.name) / "example.whl"
        self.partial = self.target.with_suffix(".whl.part")

    def test_verified_cache_skips_network_transfer(self):
        self.target.write_bytes(GOOD)
        with patch.object(fetch, "transfer") as transfer:
            fetch.fetch_wheel(self.target, HASH, [OFFICIAL])
        transfer.assert_not_called()

    def test_resume_partial(self):
        self.partial.write_bytes(GOOD[:7])

        def resume(url, partial):
            self.assertEqual(partial.read_bytes(), GOOD[:7])
            with partial.open("ab") as f:
                f.write(GOOD[7:])
            return 0, "206"

        with patch.object(fetch, "transfer", side_effect=resume):
            fetch.fetch_wheel(self.target, HASH, [MIRROR, OFFICIAL])
        self.assertEqual(self.target.read_bytes(), GOOD)
        self.assertFalse(self.partial.exists())

    def test_mirror_bad_hash_falls_back_to_verified_upstream(self):
        def transfer(url, partial):
            partial.write_bytes(b"invalid" if url == MIRROR else GOOD)
            return 0, "200"

        with patch.object(fetch, "transfer", side_effect=transfer) as mock:
            fetch.fetch_wheel(self.target, HASH, [MIRROR, OFFICIAL])
        self.assertEqual(mock.call_count, 2)
        self.assertEqual(self.target.read_bytes(), GOOD)

    def test_failed_download_keeps_partial(self):
        self.partial.write_bytes(GOOD[:8])
        with patch.object(fetch, "transfer", return_value=(18, "206")), patch.object(fetch.time, "sleep"):
            with self.assertRaises(RuntimeError):
                fetch.fetch_wheel(self.target, HASH, [MIRROR])
        self.assertFalse(self.target.exists())
        self.assertEqual(self.partial.read_bytes(), GOOD[:8])

    def test_invalid_range_restarts(self):
        self.partial.write_bytes(b"invalid oversized content")

        def transfer(url, partial):
            if partial.is_file():
                return 22, "416"
            partial.write_bytes(GOOD)
            return 0, "200"

        with patch.object(fetch, "transfer", side_effect=transfer):
            fetch.fetch_wheel(self.target, HASH, [MIRROR])
        self.assertEqual(self.target.read_bytes(), GOOD)

    def test_bad_cache_is_not_installed(self):
        self.target.write_bytes(b"corrupt")
        with patch.object(fetch, "transfer", return_value=(22, "404")):
            with self.assertRaises(RuntimeError):
                fetch.fetch_wheel(self.target, HASH, [OFFICIAL])
        self.assertFalse(self.target.exists())

    def test_upstream_index_matches_exact_filename_and_hash(self):
        filename = fetch.WHEELS[0][1]
        html = f'<a href="../{filename.replace("+", "%2B")}#sha256={HASH}">download</a>'
        with patch.object(fetch, "get_text", return_value=html):
            url, digest = fetch.official_reference("torch", filename)
        self.assertIn("%2B", url)
        self.assertEqual(digest, HASH)

    def test_torch_missing_upstream_hash_fails_closed(self):
        filename = fetch.WHEELS[0][1]
        with patch.object(fetch, "get_text", return_value=f'<a href="{filename}">download</a>'):
            with self.assertRaisesRegex(ValueError, "SHA256"):
                fetch.official_reference("torch", filename)

    def test_nvidia_fallback_uses_official_pypi_exact_file(self):
        name, filename = fetch.WHEELS[2]
        metadata = json.dumps({"urls": [{"filename": filename, "url": OFFICIAL,
                                       "digests": {"sha256": HASH}}]})
        with patch.object(fetch, "get_text", side_effect=["<html></html>", metadata]) as mock:
            self.assertEqual(fetch.official_reference(name, filename), (OFFICIAL, HASH))
        self.assertTrue(mock.call_args.args[0].startswith("https://pypi.org/pypi/"))

    def test_untrusted_hash_is_rejected(self):
        with patch.object(fetch, "transfer") as transfer:
            with self.assertRaises(ValueError):
                fetch.fetch_wheel(self.target, "", [MIRROR])
        transfer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
