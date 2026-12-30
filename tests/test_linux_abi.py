"""Regression tests for the final Linux wheel ABI gate."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

spec = importlib.util.spec_from_file_location("audit_linux_abi", Path(__file__).resolve().parents[1] / "scripts/audit_linux_abi.py")
abi = importlib.util.module_from_spec(spec)
spec.loader.exec_module(abi)


class LinuxAbiTest(unittest.TestCase):
    def test_needs_not_definitions(self):
        output = """Version definition section '.gnu.version_d' contains 1 entry:
  0x001c: Rev: 1  Name: GLIBCXX_3.4.99
Version needs section '.gnu.version_r' contains 1 entry:
  0x0010: Name: GLIBCXX_3.4.30  Flags: none
  0x0020: Name: GLIBC_2.35  Flags: none
  0x0030: Name: CXXABI_1.3.13  Flags: none
"""
        self.assertEqual(abi.required_versions(output),
                         ["CXXABI_1.3.13", "GLIBCXX_3.4.30", "GLIBC_2.35"])

    def test_numeric_and_special_versions(self):
        for v in ("GLIBC_2.9", "GLIBC_2.35", "GLIBCXX_3.4.30", "CXXABI_1.3.13",
                  "CXXABI_TM_1", "CXXABI_FLOAT128"):
            self.assertFalse(abi.unsupported_version(v, abi.LIMITS), v)
        for v in ("GLIBC_2.36", "GLIBCXX_3.4.31", "GLIBCXX_3.4.32", "CXXABI_1.3.14",
                  "GLIBC_PRIVATE", "GLIBC_ABI_DT_RELR", "CXXABI_UNKNOWN"):
            self.assertTrue(abi.unsupported_version(v, abi.LIMITS), v)

    def test_no_elf_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            wheel = Path(tmp) / "empty.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.writestr("module.py", "pass")
            with self.assertRaisesRegex(RuntimeError, "no ELF"):
                abi.audit_wheel(wheel, "readelf")

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("gcc") and shutil.which("readelf"),
                         "requires GNU tools on Linux")
    def test_real_elf_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "test.c"
            source.write_text('#include <stdio.h>\nint test(void) { return puts("test"); }\n')
            elf = root / "test.so"
            subprocess.run(["gcc", "-shared", "-fPIC", str(source), "-o", str(elf)], check=True)
            wheel = root / "test.whl"
            with zipfile.ZipFile(wheel, "w") as archive:
                archive.write(elf, "pkg/binary")
                archive.write(elf, "pkg/.libs/libnested.so.1")
                archive.writestr("pkg/module.py", "pass")
            report = abi.audit_wheel(wheel, "readelf")
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["elf_objects_checked"], 2)
            self.assertEqual(report["sha256"], abi.sha256(wheel))
            self.assertEqual(abi.audit_wheel(wheel, "readelf", max_glibc="2.1")["status"], "failed")


if __name__ == "__main__":
    unittest.main()
