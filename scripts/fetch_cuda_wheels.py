"""Download the exact Linux CPython 3.12 / CUDA 12.8 platform wheels.

Large downloads stay in a BuildKit cache mount. Mirrors are transport only:
each wheel is verified against its SHA-256 from the upstream package index.
"""
from argparse import ArgumentParser
from hashlib import sha256
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.parse import parse_qs, quote, unquote, urljoin, urlsplit
from urllib.request import Request, urlopen

TORCH_INDEX = "https://download.pytorch.org/whl/cu128/"
ALIYUN_TORCH = "https://mirrors.aliyun.com/pytorch-wheels/cu128/"
ALIYUN_PYPI = "https://mirrors.aliyun.com/pypi/simple/"
# Exact requirements observed in the official torch 2.7.1+cu128 metadata.
# The filenames also lock platform/ABI; no CPU or different CUDA variants.
WHEELS = (
    ("torch", "torch-2.7.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"),
    ("torchvision", "torchvision-0.22.1+cu128-cp312-cp312-manylinux_2_28_x86_64.whl"),
    ("nvidia-cuda-nvrtc-cu12", "nvidia_cuda_nvrtc_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"),
    ("nvidia-cuda-runtime-cu12", "nvidia_cuda_runtime_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-cuda-cupti-cu12", "nvidia_cuda_cupti_cu12-12.8.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-cudnn-cu12", "nvidia_cudnn_cu12-9.7.1.26-py3-none-manylinux_2_27_x86_64.whl"),
    ("nvidia-cublas-cu12", "nvidia_cublas_cu12-12.8.3.14-py3-none-manylinux_2_27_x86_64.whl"),
    ("nvidia-cufft-cu12", "nvidia_cufft_cu12-11.3.3.41-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-curand-cu12", "nvidia_curand_cu12-10.3.9.55-py3-none-manylinux_2_27_x86_64.whl"),
    ("nvidia-cusolver-cu12", "nvidia_cusolver_cu12-11.7.2.55-py3-none-manylinux_2_27_x86_64.whl"),
    ("nvidia-cusparse-cu12", "nvidia_cusparse_cu12-12.5.7.53-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-cusparselt-cu12", "nvidia_cusparselt_cu12-0.6.3-py3-none-manylinux2014_x86_64.whl"),
    ("nvidia-nccl-cu12", "nvidia_nccl_cu12-2.26.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-nvtx-cu12", "nvidia_nvtx_cu12-12.8.55-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("nvidia-nvjitlink-cu12", "nvidia_nvjitlink_cu12-12.8.61-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl"),
    ("nvidia-cufile-cu12", "nvidia_cufile_cu12-1.13.0.11-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl"),
    ("triton", "triton-3.3.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"),
)


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.hrefs = []

    def handle_starttag(self, tag, attrs):
        href = dict(attrs).get("href")
        if tag == "a" and href:
            self.hrefs.append(href)


def get_text(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"Accept": "text/html, application/json",
                                               "User-Agent": "SindreExt-build/1"}), timeout=45) as response:
                if urlsplit(response.geturl()).scheme != "https":
                    raise ValueError("Package index redirected to non-HTTPS")
                return response.read().decode("utf-8")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def wheel_link(index, filename):
    parser = Links()
    parser.feed(get_text(index))
    for href in parser.hrefs:
        url = urljoin(index, href)
        parts = urlsplit(url)
        if parts.scheme == "https" and unquote(parts.path.rsplit("/", 1)[-1]) == filename:
            digest = parse_qs(parts.fragment).get("sha256", [""])[0]
            return parts._replace(fragment="").geturl(), digest
    raise ValueError(f"Wheel not found at {index}: {filename}")


def valid_sha(value):
    return re.fullmatch(r"[a-fA-F0-9]{64}", value or "") is not None


def official_reference(name, filename):
    # The official PyTorch index lists the upstream NVIDIA wheels as well.
    # If an NVIDIA/Triton URL omits its digest, resolve that exact filename
    # via official PyPI metadata instead; never accept a mirror-provided hash.
    try:
        url, digest = wheel_link(TORCH_INDEX + name + "/", filename)
        if valid_sha(digest):
            return url, digest.lower()
    except (OSError, ValueError):
        if name in ("torch", "torchvision"):
            raise
    if name in ("torch", "torchvision"):
        raise ValueError(f"Missing authoritative SHA256: {filename}")
    version = filename.split("-")[1]
    metadata = json.loads(get_text(f"https://pypi.org/pypi/{name}/{version}/json"))
    for item in metadata["urls"]:
        if item["filename"] == filename and valid_sha(item["digests"]["sha256"]):
            url = item["url"]
            if urlsplit(url).scheme == "https":
                return url, item["digests"]["sha256"].lower()
    raise ValueError(f"No authoritative SHA256 for {filename}")


def mirror_reference(name, filename):
    if name in ("torch", "torchvision"):
        return ALIYUN_TORCH + quote(filename, safe="")
    if name == "triton":
        # PyTorch's mirror need not carry every Triton wheel.
        try:
            return wheel_link(ALIYUN_TORCH + "triton/", filename)[0]
        except (OSError, ValueError):
            pass
    try:
        return wheel_link(ALIYUN_PYPI + name + "/", filename)[0]
    except (OSError, ValueError):
        return None


def digest_file(path):
    digest = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transfer(url, partial):
    cmd = ["curl", "--fail", "--location", "--proto", "=https", "--proto-redir", "=https",
           "--connect-timeout", "20", "--speed-time", "120", "--speed-limit", "1024",
           "--output", str(partial), "--write-out", "%{http_code}"]
    if partial.exists() and partial.stat().st_size:
        cmd += ["--continue-at", "-"]
    result = subprocess.run([*cmd, url], check=False, stdout=subprocess.PIPE, text=True)
    return result.returncode, result.stdout.strip()


def fetch_wheel(target, expected_sha, sources):
    if not valid_sha(expected_sha):
        raise ValueError("Missing or invalid upstream SHA256")
    if target.is_file():
        if digest_file(target) == expected_sha:
            print(f"Verified cached wheel: {target.name}", flush=True)
            return
        target.unlink()
    partial = target.with_suffix(".whl.part")
    if partial.is_file() and digest_file(partial) == expected_sha:
        partial.replace(target)
        return
    for url in dict.fromkeys(sources):
        if not url:
            continue
        if urlsplit(url).scheme != "https":
            raise ValueError("Wheel downloads must use HTTPS")
        for attempt in range(3):
            offset = partial.stat().st_size if partial.exists() else 0
            print(f"Downloading {target.name} from {urlsplit(url).netloc} (resume {offset} bytes)", flush=True)
            result, status = transfer(url, partial)
            if result == 0 and partial.is_file():
                if digest_file(partial) == expected_sha:
                    partial.replace(target)
                    print(f"Verified SHA256 {expected_sha}: {target.name}", flush=True)
                    return
                # The bytes were complete but not the official wheel. Don't
                # append another source to a complete, untrusted response.
                partial.unlink()
                print(f"Hash mismatch for {target.name}, trying next source", flush=True)
                break
            if result in (22, 33, 36):
                # HTTP error or unsupported range; only discard partial data
                # for a range error, otherwise preserve for another source.
                if (result in (33, 36) or status == "416") and offset:
                    partial.unlink(missing_ok=True)
                    continue
                break
            if attempt < 2:
                time.sleep(2 ** attempt)
    # Preserve incomplete downloads for the next build, never install them.
    raise RuntimeError(f"Unable to download and verify {target.name}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--mirror", choices=("official", "aliyun"), default="official")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, filename in WHEELS:
        upstream, digest = official_reference(name, filename)
        sources = [upstream]
        if args.mirror == "aliyun":
            sources.insert(0, mirror_reference(name, filename))
        target = args.cache / filename
        fetch_wheel(target, digest, sources)
        paths.append(str(target))
    # Explicit file operands prevent pip from selecting other CUDA builds.
    # Resolve only the remaining ordinary dependencies from PIP_INDEX_URL.
    subprocess.run([sys.executable, "-m", "pip", "install", "--only-binary=:all:",
                    *paths, "numpy", "trimesh", "packaging"], check=True)


if __name__ == "__main__":
    main()
