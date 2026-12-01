import os
from pathlib import Path
import subprocess
import sys

import pytest

LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "libero-grouped.sh"
GPU_UUID = "GPU-00000000-1111-2222-3333-444444444444"


@pytest.fixture
def launch(tmp_path):
    log = tmp_path / "uv.log"
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/sh\nprintf "%s\\n" "$*" >> "$UV_LOG"\n'
        'exec "$TEST_PYTHON" -\n'
    )
    uv.chmod(0o755)

    def run(devices, count=0):
        (tmp_path / "torch.py").write_text(
            f"class cuda:\n"
            f"    is_available = staticmethod(lambda: {count} > 0)\n"
            f"    device_count = staticmethod(lambda: {count})\n"
        )
        env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}",
               "PYTHONPATH": str(tmp_path), "UV_LOG": str(log), "TEST_PYTHON": sys.executable}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        if devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = devices
        output = tmp_path / "run"
        completed = subprocess.run(["bash", str(LAUNCHER), "gate", "missing-release", str(output)],
                                   cwd=tmp_path, env=env, capture_output=True, text=True)
        assert completed.returncode != 0 and not output.exists()
        return completed.stderr, log.read_text().splitlines() if log.exists() else []

    return run


@pytest.mark.parametrize("devices", [None, "0,2", f"{GPU_UUID},{GPU_UUID}"])
def test_invalid_gpu_selection_fails_before_uv(launch, devices):
    stderr, calls = launch(devices)
    assert "exactly one leased physical GPU UUID" in stderr
    assert calls == []


@pytest.mark.parametrize("count", [0, 2])
def test_encoder_runtime_visibility_is_checked_before_staging(launch, count):
    stderr, calls = launch(GPU_UUID, count)
    assert "encoder runtime must see exactly one available CUDA GPU" in stderr
    assert calls == ["run --project encoder-cu128 --locked python -"]
