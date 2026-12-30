"""Linux stage handoff works across failed-job retries without mixing runs."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "collect_linux_stages.sh"
GROUPS = "core point-cloud graph render sparse geometry acceleration attention".split()


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux CUDA jobs")
class StageHandoffTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.project = self.root / "wheel storage"
        self.env = {**os.environ, "SINDRE_PROJECT": str(self.project),
                    "GITHUB_RUN_ID": "912", "GITHUB_RUN_ATTEMPT": "2"}

    def stage(self, name, attempt=1, run=912):
        directory = self.project / "wheels/runner" / f"{run}-{attempt}" / f"stage-{name}"
        source = directory / "stage"
        source.mkdir(parents=True)
        data = f'{{"attempt": {attempt}}}'.encode()
        (source / "manifest.json").write_bytes(data)
        (directory / "stage.sha256").write_text(hashlib.sha256(data).hexdigest() + "  manifest.json\n")
        return directory

    def collect(self):
        return subprocess.run(["bash", str(SCRIPT)], cwd=self.root, env=self.env,
                              capture_output=True, text=True)

    def test_prefers_newest_successful_attempt_in_this_run(self):
        for group in GROUPS:
            self.stage(group)
        self.stage("core", 2)
        self.stage("graph", 2).joinpath("stage.sha256").unlink()
        self.stage("sparse", 3)
        result = self.collect()
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        for group in GROUPS:
            data = (self.root / "stages" / group / "manifest.json").read_text()
            self.assertEqual(data, '{"attempt": 2}' if group == "core" else '{"attempt": 1}')

    def test_rejects_other_runs_and_incomplete_stages(self):
        for group in GROUPS[1:]:
            self.stage(group)
        self.stage("core", run=911)
        self.stage("core").joinpath("stage.sha256").unlink()
        result = self.collect()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("core", result.stderr + result.stdout)

    def test_changed_handoff_must_not_roll_back_silently(self):
        for group in GROUPS:
            self.stage(group)
        self.stage("core", 2).joinpath("stage/manifest.json").write_text("{}")
        result = self.collect()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("manifest.json", result.stderr + result.stdout)
