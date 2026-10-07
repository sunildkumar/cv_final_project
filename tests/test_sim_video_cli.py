"""The demo's CLI must remain usable in CPU CI without simulation extras."""

import subprocess
import sys


def test_help_does_not_import_native_simulation_dependencies(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", """
import sys
from cv_final_project.sim_video import parse_args
try:
    parse_args(["--help"])
except SystemExit as error:
    assert error.code == 0
assert not any(name in sys.modules for name in ("mani_skill", "sapien", "torch", "imageio"))
"""],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--output" in result.stdout


def test_odd_video_dimensions_are_rejected_before_loading_renderer(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-m", "cv_final_project.sim_video", "--size", "255"],
        cwd=tmp_path, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "--size must be even" in result.stderr
