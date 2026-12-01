"""Run one bounded LIBERO task queue per leased GPU on a Linux server."""

import argparse
from contextlib import ExitStack, contextmanager
import ctypes
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from .collection import CollectionPlan, digest, write_json


def _output(*command):
    return subprocess.check_output(command, text=True).strip()


@contextmanager
def _lease(path):
    with path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"lease already held: {path}") from exc
        yield file


def _gpu_status(index):
    row = _output(
        "nvidia-smi", "-i", str(index), "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    physical, uuid, memory, utilization = (part.strip() for part in row.split(","))
    if int(physical) != index or not uuid.startswith("GPU-"):
        raise RuntimeError(f"unexpected physical GPU identity for index {index}: {row}")
    return uuid, int(memory), int(utilization)


def _verify_device(index, uuid):
    """Check that the mask selects the leased GPU for both Torch and robosuite."""
    import torch

    if torch.cuda.device_count() != 1 or f"GPU-{torch.cuda.get_device_properties(0).uuid}" != uuid:
        raise RuntimeError(f"CUDA ordinal {index} does not select {uuid}")
    egl = ctypes.CDLL("libEGL.so.1")
    egl.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    egl.eglGetProcAddress.restype = ctypes.c_void_p
    display_proc = egl.eglGetProcAddress(b"eglQueryDevicesEXT")
    attribute_proc = egl.eglGetProcAddress(b"eglQueryDeviceAttribEXT")
    if not display_proc or not attribute_proc:
        raise RuntimeError("EGL device enumeration is unavailable")
    query_devices = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_int),
    )(display_proc)
    query_attribute = ctypes.CFUNCTYPE(
        ctypes.c_uint, ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_ssize_t),
    )(attribute_proc)
    devices = (ctypes.c_void_p * (index + 1))()
    count = ctypes.c_int()
    cuda_ordinal = ctypes.c_ssize_t(-1)
    # EGL_CUDA_DEVICE_NV gives the CUDA ordinal after applying visibility.
    if (not query_devices(len(devices), devices, ctypes.byref(count)) or index >= count.value
            or not query_attribute(devices[index], 0x323A, ctypes.byref(cuda_ordinal))
            or cuda_ordinal.value != 0):
        raise RuntimeError(f"EGL device {index} does not map to {uuid}")


def _gpu_environment(index):
    env = os.environ.copy()
    for key in ("LIBERO_CONFIG_PATH", "CV_LIBERO_ASSETS_PATH"):
        env.pop(key, None)
    # The pinned robosuite requires the numeric EGL index in CUDA_VISIBLE_DEVICES.
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(index),
               MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID=str(index))
    env.setdefault("OMP_NUM_THREADS", "2")
    return env


def _pending_tasks(output, plan, commit):
    expected = {"plan_sha256": plan.sha256, "git_commit": commit}
    pending = []
    for task in plan.task_ids:
        task_root = output / f"task-{task:02d}"
        if (output / f"task-{task:02d}.lock").exists():
            raise RuntimeError(f"task {task} has a lock; verify its owner before resuming")
        identity = task_root / "identity.json"
        if identity.exists() and json.loads(identity.read_text()) != expected:
            raise RuntimeError(f"task {task} belongs to another plan or commit")
        report = task_root / "task-report.json"
        if not report.exists():
            pending.append(task)
            continue
        result = json.loads(report.read_text())
        if not identity.exists() or result["plan_sha256"] != plan.sha256 or result["task_id"] != task:
            raise RuntimeError(f"task {task} has a mismatched completion report")
        if not result["complete"]:
            pending.append(task)
    return pending


def _stop_workers(active):
    processes = [worker for worker in active.values() if worker.poll() is None]
    for worker in processes:
        try:
            os.killpg(worker.pid, signal.SIGINT)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + 30
    for worker in processes:
        try:
            worker.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            worker.wait()


def _collect(output, plan_path, queues, args_by_gpu, output_lease, run):
    active = {}
    active_tasks = {}
    failed = []
    try:
        while queues or active:
            for index in list(queues):
                if index in active:
                    continue
                tasks = queues[index]
                env, gpu_lease = args_by_gpu[index]
                if failed or not tasks:
                    del queues[index]
                    gpu_lease.close()
                    continue
                task = tasks.pop(0)
                command = [sys.executable, "-m", "cv_final_project.video.collection", "collect",
                           "--plan", str(plan_path), "--output", str(output), "--task-id", str(task)]
                if (output / f"task-{task:02d}").is_dir():
                    command.append("--resume")
                log = run / f"gpu-{index}-task-{task:02d}.log"
                with log.open("xb") as file:
                    active[index] = subprocess.Popen(
                        command, env=env, stdout=file, stderr=subprocess.STDOUT, start_new_session=True,
                        pass_fds=(gpu_lease.fileno(), output_lease),
                    )
                active_tasks[index] = task
                print(f"GPU {index} started task {task} (PID {active[index].pid}) — {log}", flush=True)
            if active:
                time.sleep(1)
            for index, worker in list(active.items()):
                code = worker.poll()
                if code is None:
                    continue
                task = active_tasks.pop(index)
                del active[index]
                print(f"GPU {index} finished task {task} with exit {code}", flush=True)
                if code:
                    failed.append(task)
    finally:
        _stop_workers(active)
    return failed


def collect_parallel(plan_source, output, indices):
    if not indices or len(set(indices)) != len(indices) or min(indices) < 0:
        raise ValueError("provide distinct nonnegative physical GPU indices")
    plan_source, output = plan_source.resolve(strict=True), output.resolve()
    plan = CollectionPlan.read(plan_source)
    repo = Path(_output("git", "rev-parse", "--show-toplevel"))
    commit = _output("git", "rev-parse", "HEAD")
    if any(path != ".DS_Store" for path in _output("git", "diff", "HEAD", "--name-only").splitlines()):
        raise RuntimeError("commit tracked changes before collecting")
    metadata = output / ".orchestration"
    metadata.mkdir(parents=True, exist_ok=True)
    with _lease(metadata / "dispatch.lock") as dispatcher, ExitStack() as leases:
        tasks = _pending_tasks(output, plan, commit)
        if not tasks:
            print("All planned tasks are already complete.", flush=True)
            return 0
        plan_path = metadata / "plan.json"
        source_bytes = plan_source.read_bytes()
        if plan_path.exists() and plan_path.read_bytes() != source_bytes:
            raise RuntimeError("use the original plan bytes to resume")
        if not plan_path.exists():
            with plan_path.open("xb") as file:
                file.write(source_bytes)
        if CollectionPlan.read(plan_path) != plan:
            raise RuntimeError("plan changed during admission")

        # Stripe tasks in their plan order, preserving each assignment on resume.
        all_queues = {index: plan.task_ids[offset::len(indices)] for offset, index in enumerate(indices)}
        queues = {index: [task for task in assigned if task in tasks]
                  for index, assigned in all_queues.items() if any(task in tasks for task in assigned)}
        args_by_gpu, identities = {}, {}
        for index in sorted(queues):
            uuid, _, _ = _gpu_status(index)
            lease = leases.enter_context(_lease(Path(f"/run/lock/cv-final-project-{uuid}.lock")))
            locked_status = _gpu_status(index)
            compute = _output("nvidia-smi", "-i", uuid, "--query-compute-apps=pid", "--format=csv,noheader")
            if locked_status[0] != uuid or locked_status[1] > 64 or locked_status[2] or compute:
                raise RuntimeError(f"GPU {index} changed identity or is busy: {locked_status}")
            env = _gpu_environment(index)
            subprocess.run(
                [sys.executable, "-c",
                 "import sys; from cv_final_project.video.collection_parallel import _verify_device; "
                 "_verify_device(int(sys.argv[1]), sys.argv[2])", str(index), uuid],
                env=env, check=True, timeout=60, pass_fds=(lease.fileno(), dispatcher.fileno()),
            )
            args_by_gpu[index] = (env, lease)
            identities[index] = uuid

        run = metadata / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        run.mkdir()
        write_json(run / "start.json", {
            "commit": commit, "server_lock_sha256": digest(repo / "server/uv.lock"),
            "plan_file_sha256": digest(plan_path), "plan_sha256": plan.sha256,
            "hostname": os.uname().nodename, "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
            "pid": os.getpid(), "gpu_uuids": identities, "task_assignment": all_queues,
        })
        try:
            failed = _collect(output, plan_path, queues, args_by_gpu, dispatcher.fileno(), run)
        except BaseException as exc:
            write_json(run / "exit.json", {"complete": False, "error_type": type(exc).__name__})
            raise
        write_json(run / "exit.json", {"failed_tasks": failed, "complete": not failed})
        return int(bool(failed))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--devices", required=True, type=int, nargs="+", help="physical nvidia-smi indices")
    args = parser.parse_args(argv)

    def stop(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    try:
        return collect_parallel(args.plan, args.output, args.devices)
    except KeyboardInterrupt:
        return 130
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"Collection stopped: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
