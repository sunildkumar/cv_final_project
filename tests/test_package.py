"""Verify that the installed package imports outside the repository."""

import subprocess
import sys


def test_package_imports_from_another_directory(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "import cv_final_project"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
