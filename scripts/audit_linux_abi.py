#!/usr/bin/env python3
"""Audit ELF version requirements of every binary in a Linux wheel."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

LIMITS = {"GLIBC": "2.35", "GLIBCXX": "3.4.30", "CXXABI": "1.3.13"}
ELF_MAGIC = b"\x7fELF"
VERSION_RE = re.compile(r"Name:\s+((?:GLIBCXX|GLIBC|CXXABI)_[^\s]+)")
# These nonnumeric C++ ABI labels exist in Ubuntu 22.04's libstdc++.
KNOWN_SPECIAL = {"CXXABI_TM_1", "CXXABI_FLOAT128"}


def version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.split("_", 1)[-1].split("."))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def required_versions(output: str) -> list[str]:
    # Only version NEEDS, not definitions in bundled shared libraries.
    needs = re.search(r"^Version needs section[^\n]*\n(.*?)(?=^Version .* section|\Z)",
                      output, re.M | re.S)
    return sorted(set(VERSION_RE.findall(needs[1]))) if needs else []


def unsupported_version(version: str, limits: dict[str, str]) -> bool:
    if version in KNOWN_SPECIAL:
        return False
    family, _, number = version.partition("_")
    # Fail closed for GLIBC_PRIVATE, GLIBC_ABI_DT_RELR and unknown labels.
    return not re.fullmatch(r"\d+(?:\.\d+)+", number) or version_tuple(number) > version_tuple(limits[family])


def audit_wheel(wheel: Path, readelf: str, maximum: str = "GLIBCXX_3.4.30",
                *, max_glibc: str = "2.35", max_cxxabi: str = "1.3.13") -> dict:
    limits = {"GLIBC": max_glibc.removeprefix("GLIBC_"),
              "GLIBCXX": maximum.removeprefix("GLIBCXX_"),
              "CXXABI": max_cxxabi.removeprefix("CXXABI_")}
    for limit in limits.values():
        version_tuple(limit)
    objects, failures = [], []
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="sindreext-abi-") as temp:
        target = Path(temp) / "object.elf"
        for info in archive.infolist():
            if info.is_dir():
                continue
            with archive.open(info) as member:
                if member.read(4) != ELF_MAGIC:
                    continue
                # Avoid extracting archive paths/symlinks, and reuse disk space.
                with target.open("wb") as dest:
                    dest.write(ELF_MAGIC)
                    shutil.copyfileobj(member, dest)
            result = subprocess.run([readelf, "--wide", "--version-info", str(target)],
                                    check=True, capture_output=True, text=True,
                                    env={**os.environ, "LC_ALL": "C"})
            required = required_versions(result.stdout)
            too_new = [v for v in required if unsupported_version(v, limits)]
            objects.append({"path": info.filename, "required_versions": required,
                            "required_glibcxx": [v for v in required if v.startswith("GLIBCXX_")]})
            if too_new:
                failures.append({"path": info.filename, "unsupported": too_new})
    if not objects:
        raise RuntimeError("wheel contains no ELF objects")
    return {"wheel": wheel.name, "sha256": sha256(wheel), "limits": limits,
            "max_glibcxx": "GLIBCXX_" + limits["GLIBCXX"],
            "elf_objects_checked": len(objects), "objects": objects,
            "failures": failures, "status": "failed" if failures else "passed"}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--readelf", default="readelf")
    for family, limit in LIMITS.items():
        parser.add_argument("--max-" + family.lower(), default=limit)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit_wheel(args.wheel, args.readelf, args.max_glibcxx,
                         max_glibc=args.max_glibc, max_cxxabi=args.max_cxxabi)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["failures"]:
        print("ERROR: wheel exceeds the Ubuntu 22.04 ABI baseline", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
