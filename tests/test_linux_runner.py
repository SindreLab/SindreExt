"""Exercise the Linux container dispatcher without Docker or GPUs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux dispatcher")
class ContainerRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.project = self.root / "project"
        self.project.mkdir()
        self.log = self.root / "docker.log"
        bindir = self.root / "bin"
        bindir.mkdir()
        mock = bindir / "docker"
        mock.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "with open(os.environ['MOCK_LOG'], 'a') as out:\n"
            "    out.write(json.dumps(sys.argv[1:]) + '\\n')\n"
            "if sys.argv[1] == 'info' and os.getenv('MOCK_NO_DAEMON'):\n"
            "    sys.exit(1)\n"
            "if sys.argv[1:3] == ['image', 'inspect']:\n"
            "    print('sha256:mockimage')\n"
            "if sys.argv[1] == 'run' and 'nvidia-smi' in sys.argv and os.getenv('MOCK_NO_GPU'):\n"
            "    sys.exit(1)\n"
        )
        mock.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{bindir}:{os.environ['PATH']}",
                    "SINDRE_PROJECT": str(self.project), "SINDRE_LINUX_MODE": "container",
                    "MOCK_LOG": str(self.log), "SINDRE_CUDA_REGISTRY": "docker.1ms.run", "SINDRE_PYTHON_MIRROR": "aliyun"}

        # Keep an enclosing workflow's mirror selection out of override tests.
        self.env.pop("SINDRE_PIP_MIRROR", None)
        self.env.pop("SINDRE_CUDA_WHEEL_MIRROR", None)

    def run_dispatcher(self, **overrides):
        result = subprocess.run(["bash", "scripts/runner_linux.sh"], cwd=ROOT,
                                env={**self.env, **overrides}, text=True,
                                capture_output=True)
        calls = [json.loads(line) for line in self.log.read_text().splitlines()]
        return result, calls

    def test_container_path_uses_gpu_and_isolated_mounts(self):
        result, calls = self.run_dispatcher()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual([c[0] for c in calls], ["info", "build", "image", "run", "run"])
        self.assertIn("linux/amd64", calls[1])
        self.assertIn("CUDA_REGISTRY=docker.1ms.run", calls[1])
        self.assertIn("PYTHON_MIRROR=aliyun", calls[1])
        self.assertIn("PYTHON_INDEX_URL=https://mirrors.aliyun.com/pypi/simple", calls[1])
        self.assertIn("nvidia-smi", calls[3])
        run = calls[4]
        self.assertIn("--gpus", run)
        self.assertIn("--user", run)
        self.assertNotIn("--privileged", run)
        mounts = [run[i+1] for i, arg in enumerate(run) if arg == "--mount"]
        self.assertEqual(mounts, [
            f"type=bind,source={ROOT},target=/workspace/sindre_ext",
            f"type=bind,source={self.project}/wheels,target=/sindre-project/wheels",
        ])
        self.assertIn("SINDRE_BUILD_PYTHON=/opt/sindre-python/bin/python3.12", run)
        image_args = [arg for arg in run if arg.startswith("SINDRE_BUILD_IMAGE=")]
        self.assertEqual(len(image_args), 1)
        self.assertRegex(image_args[0], r"^SINDRE_BUILD_IMAGE=sindre-ext-cuda128-jammy:[0-9a-f]+-aliyun$")
        self.assertNotIn("SINDRE_BUILD_IMAGE=sha256:", run)

    def test_tsinghua_pip_and_pinned_cuda_have_independent_sources(self):
        self.env.pop("SINDRE_PYTHON_MIRROR")
        self.env.pop("SINDRE_CUDA_REGISTRY")
        result, calls = self.run_dispatcher(SINDRE_CUDA_WHEEL_MIRROR="aliyun")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        index = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
        self.assertIn("CUDA_REGISTRY=docker.1ms.run", calls[1])
        self.assertIn("PYTHON_MIRROR=aliyun", calls[1])
        self.assertIn("PYTHON_INDEX_URL=" + index, calls[1])
        self.assertIn("PIP_INDEX_URL=" + index, calls[4])

    def test_runner_pip_choice_overrides_legacy_mirror(self):
        result, calls = self.run_dispatcher(SINDRE_PIP_MIRROR="tsinghua", PIP_INDEX_URL="https://ambient.invalid/simple")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PYTHON_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple", calls[1])
        self.assertIn("PIP_INDEX_URL=https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple", calls[4])

    def test_reject_unknown_pip_mirror_before_launch(self):
        self.log.touch()
        result, calls = self.run_dispatcher(SINDRE_PIP_MIRROR="unknown")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(calls, [])

    def test_official_registry_override(self):
        result, calls = self.run_dispatcher(SINDRE_CUDA_REGISTRY="docker.io")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("CUDA_REGISTRY=docker.io", calls[1])

    def test_official_python_mirror_override(self):
        result, calls = self.run_dispatcher(SINDRE_PYTHON_MIRROR="official")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PYTHON_INDEX_URL=https://pypi.org/simple", calls[1])

    def test_reject_unapproved_registry(self):
        result, calls = self.run_dispatcher(SINDRE_CUDA_REGISTRY="unexpected.example")
        self.assertEqual(result.returncode, 2)
        self.assertEqual([c[0] for c in calls], ["info"])

    def test_daemon_unavailable_fails_before_build(self):
        result, calls = self.run_dispatcher(MOCK_NO_DAEMON="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([c[0] for c in calls], ["info"])
        self.assertIn("Docker is unavailable", result.stdout)

    def test_gpu_unavailable_fails_before_compile(self):
        result, calls = self.run_dispatcher(MOCK_NO_GPU="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual([c[0] for c in calls], ["info", "build", "image", "run"])
        self.assertIn("GPU passthrough unavailable", result.stdout)


if __name__ == "__main__":
    unittest.main()
