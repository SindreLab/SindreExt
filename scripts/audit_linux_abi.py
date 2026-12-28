#!/usr/bin/env python3
"""Audit Linux ELF symbol-version requirements inside a SindreExt wheel."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

VERSION_RE = re.compile(r"Name: (GLIBCXX_[0-9.]+)")
ELF_MAGIC = b"\x7fELF"


def version_tuple(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in value.removeprefix("GLIBCXX_").split("."))


def audit_wheel(wheel: Path, readelf: str, maximum: str) -> dict:
    maximum_tuple = version_tuple(maximum)
    objects = []
    failures = []
    with zipfile.ZipFile(wheel) as archive, tempfile.TemporaryDirectory(prefix="sindreext-abi-") as temp:
        root = Path(temp)
        for info in archive.infolist():
            if info.is_dir():
                continue
            data = archive.read(info)
            if not data.startswith(ELF_MAGIC):
                continue
            target = root / str(len(objects))
            target.write_bytes(data)
            result = subprocess.run(
                [readelf, "--version-info", str(target)],
                check=True, capture_output=True, text=True,
            )
            # Only version requirements matter; exported version definitions
            # do not impose a runtime requirement on the host.
            needs = result.stdout.split("Version needs section", 1)
            required = VERSION_RE.findall(needs[1]) if len(needs) == 2 else []
            unique = sorted(set(required), key=version_tuple)
            too_new = [version for version in unique if version_tuple(version) > maximum_tuple]
            objects.append({"path": info.filename, "required_glibcxx": unique})
            if too_new:
                failures.append({"path": info.filename, "unsupported": too_new})

    if not objects:
        raise RuntimeError("wheel contains no ELF shared objects")
    return {
        "wheel": wheel.name,
        "max_glibcxx": maximum,
        "elf_objects_checked": len(objects),
        "objects": objects,
        "failures": failures,
        "status": "failed" if failures else "passed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheel", type=Path)
    parser.add_argument("--readelf", default="readelf")
    parser.add_argument("--max-glibcxx", default="GLIBCXX_3.4.29")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    maximum = args.max_glibcxx
    if not maximum.startswith("GLIBCXX_"):
        maximum = "GLIBCXX_" + maximum
    report = audit_wheel(args.wheel, args.readelf, maximum)
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if report["failures"]:
        print(
            f"ERROR: wheel requires GLIBCXX newer than {maximum}; "
            "it is not compatible with the Ubuntu 22.04 libstdc++ baseline.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
