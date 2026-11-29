#!/usr/bin/env bash
# Recover a stopped legacy cache and run exactly two approved replacement shards.
# The caller fences the old continuation and stops the old worker before using this.
set -euo pipefail

fail() { printf 'parallel cache resume: %s\n' "$*" >&2; exit 1; }
[[ $# == 2 && $2 =~ ^[0-9a-f]{64}$ ]] || fail 'usage: resume_parallel_pilot.sh REVIEWED_PLAN.json SHA256'
[[ $(hostname -s) == floodcity ]] || fail 'this runner is restricted to floodcity'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f encoder-cu128/uv.lock ]] || fail 'run from the repository root'
[[ -z $(git status --porcelain) ]] || fail 'checkout must be clean'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set prepared encoder UV_PROJECT_ENVIRONMENT'
plan=$(realpath -e -- "$1")
plan_sha=$2
commit=$(git rev-parse HEAD)
boot_id=$(cat /proc/sys/kernel/random/boot_id)
host=$(hostname)
python="$UV_PROJECT_ENVIRONMENT/bin/python"

# Output checked settings as one field per line. Validate all paths before making
# a new directory and refuse an original run that actually completed.
settings=$("$python" - "$plan" "$plan_sha" "$commit" "$boot_id" "$host" <<'PY'
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

plan_path, plan_sha, commit, boot_id, host = sys.argv[1:]
legacy_commit = "f016d89e063ffbb2ad1ece336fe0de40e5bd5474"
revision = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


def require(condition, message):
    if not condition:
        raise SystemExit(f"parallel cache resume: {message}")


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def expired(pid):
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except FileNotFoundError:
        return True
    return stat.rsplit(") ", 1)[1].split()[0] in {"Z", "X"}


def uuid(value):
    return isinstance(value, str) and bool(re.fullmatch(
        r"GPU-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", value,
    ))


def existing(value, directory=False):
    require(isinstance(value, str) and Path(value).is_absolute(), f"expected absolute path: {value!r}")
    path = Path(value).resolve(strict=True)
    require(path.is_dir() if directory else path.is_file(), f"unexpected path type: {path}")
    return path


def positive(value, context):
    require(type(value) is int and value > 0, f"invalid {context}")
    return value


raw = Path(plan_path).read_bytes()
require(digest(raw) == plan_sha, "plan digest differs from review")
plan = json.loads(raw)
require(plan.get("schema_version") == 1 and plan["expected_commit"] == commit
        and plan["boot_id"] == boot_id, "plan does not match this clean commit and boot")
require(plan.get("old_cache_commit") == legacy_commit, "plan must name the admitted legacy cache commit")
require(plan.get("encoder_lock_sha256") == digest(Path("encoder-cu128/uv.lock").read_bytes()),
        "encoder lock digest differs from review")

source = existing(plan["source_manifest"])
source_raw = source.read_bytes()
source_sha = digest(source_raw)
require(source_sha == plan["source_manifest_sha256"], "source manifest differs from review")
source_doc = json.loads(source_raw)
counts = Counter(row["split"] for row in source_doc["records"])
require(counts == {"train": 5000, "validation": 2500, "test": 2500},
        "source split inventory differs from the fixed pilot")
old = existing(plan["old_cache_root"], directory=True)
old_exit = existing(plan["old_cache_exit_file"])
exit_raw = old_exit.read_bytes()
require(1 <= len(exit_raw) <= 5 and re.fullmatch(rb"[1-9][0-9]{0,2}\n?", exit_raw)
        and int(exit_raw) <= 255, "expected actual nonzero original cache exit status")
if "old_cache_exit_sha256" in plan:
    require(digest(exit_raw) == plan["old_cache_exit_sha256"], "original exit receipt differs from review")
supervisor = positive(plan["old_cache_pid"], "old worker supervisor PID")
require(expired(supervisor), f"old worker supervisor PID {supervisor} has not expired")
admission_lines = (old / "admission.txt").read_text().splitlines()
admission = {}
for line in admission_lines:
    key, separator, value = line.partition("=")
    require(bool(separator) and key not in admission, "invalid original admission record")
    admission[key] = value
launcher_pid = positive(int(admission["launcher_pid"]), "old launcher PID")
require(expired(launcher_pid), f"old launcher PID {launcher_pid} has not expired")
if "old_continuation_pid" in plan:
    continuation = positive(plan["old_continuation_pid"], "old continuation PID")
    require(expired(continuation), f"old continuation PID {continuation} has not expired")
prior = json.loads((old / "cache-pilot.json").read_bytes())
workers = plan["workers"]
require(isinstance(workers, list) and [row["gpu_index"] for row in workers] == [0, 2],
        "expected workers ordered by physical GPU indices 0 and 2")
gpu0, gpu2 = (row["gpu_uuid"] for row in workers)
require(all(uuid(value) for value in (gpu0, gpu2)) and gpu0 != gpu2, "invalid or repeated GPU UUID")
lock = f"/run/lock/cv-final-project-{gpu0}.lock"
require(all(admission.get(k) == v for k, v in {
    "commit": legacy_commit, "host": host, "boot_id": boot_id, "gpu_uuid": gpu0, "lock": lock,
}.items()), "original worker admission identity differs")
require(all(prior.get(k) == v for k, v in {
    "mode": "full", "source_commit": legacy_commit, "host": host, "boot_id": boot_id,
    "gpu_uuid": gpu0, "source_manifest_sha256": source_sha, "model_revision": revision,
    "clip_batch_size": 1, "include_future": True,
}.items()) and prior.get("status") in {"started", "failed"}, "original cache report is not an interrupted run")
require(not (old / "embeddings/manifest.json").exists(), "original cache already has a completed manifest")
require((old / "embeddings").is_dir(), "original cache has no archive directory")
require(Path(lock).is_file(), "original GPU lease file is missing")

planned_output = Path(plan["output_root"])
require(planned_output.is_absolute() and not planned_output.is_symlink(), "output_root must be an absolute fresh path")
output = planned_output.resolve()
work = output.with_name(f"{output.name}.work")
require(output.parent.is_dir() and not output.exists() and not work.exists() and not work.is_symlink(),
        "output_root and its sibling .work directory must both be new")
require(not any(path.is_relative_to(parent) for path in (output, work) for parent in (old, source.parent)),
        "output must be outside the source and original cache directories")
require(shutil.disk_usage(output.parent).free >= 1024**3, "need at least 1 GiB free for recovery and merge")

batch = workers[0]["clip_batch_size"]
require(type(batch) is int and batch in {1, 2, 4, 8}
        and workers[1]["clip_batch_size"] == batch, "both workers must use the chosen benchmark batch")
gpu2_bench = existing(workers[1]["benchmark_report"])
gpu2_bench_sha = workers[1]["benchmark_sha256"]
require(digest(gpu2_bench.read_bytes()) == gpu2_bench_sha, "reviewed GPU 2 benchmark differs")
bench_commit = workers[1].get("benchmark_commit", commit)
require(isinstance(bench_commit, str) and re.fullmatch(r"[0-9a-f]{40}", bench_commit),
        "expected pinned benchmark producer commit")
require(not output.is_relative_to(gpu2_bench.parent) and not work.is_relative_to(gpu2_bench.parent),
        "output must be outside the benchmark directory")
fields = (
    source, source_sha, old, output, work, gpu0, gpu2, lock, batch,
    positive(workers[0]["timeout_seconds"], "GPU 0 shard timeout"),
    positive(workers[1]["timeout_seconds"], "GPU 2 shard timeout"),
    positive(plan.get("qualification_timeout_seconds", 600), "GPU 0 qualification timeout"),
    gpu2_bench, gpu2_bench_sha, bench_commit, len(source_doc["records"]),
)
for value in fields:
    line = str(value)
    require(not any(ord(char) < 32 for char in line), "control character in a plan field")
    print(line)
PY
) || fail 'reviewed plan preflight failed'
mapfile -t fields <<<"$settings"
[[ ${#fields[@]} == 16 ]] || fail 'incomplete plan preflight'
source=${fields[0]} source_sha=${fields[1]} old=${fields[2]} output=${fields[3]} work=${fields[4]}
gpu0=${fields[5]} gpu2=${fields[6]} lock=${fields[7]} batch=${fields[8]}
timeout0=${fields[9]} timeout2=${fields[10]} smoke_timeout=${fields[11]}
gpu2_bench=${fields[12]} gpu2_bench_sha=${fields[13]} bench_commit=${fields[14]} total=${fields[15]}
[[ $boot_id == "$(cat /proc/sys/kernel/random/boot_id)" ]] || fail 'boot changed during preflight'
flock --nonblock "$lock" true || fail 'original worker lease remains held'

check_benchmark() {
    "$python" - "$1" "$2" "$3" "$4" "$5" "$6" "$batch" "$source_sha" "$old" "$boot_id" "$host" <<'PY'
import hashlib
import json
import math
from pathlib import Path
import re
import sys

path, expected_sha, uuid, gpu_index, commit, require_fastest, batch, source_sha, old, boot, host = sys.argv[1:]
path = Path(path)
raw = path.read_bytes()
if expected_sha and hashlib.sha256(raw).hexdigest() != expected_sha:
    raise SystemExit("benchmark bytes differ from review")
data = json.loads(raw)
launcher = path.parent.with_name(path.parent.name + ".launcher")
admission = dict(line.split("=", 1) for line in (launcher / "admission.txt").read_text().splitlines())
expected = {
    "host": host, "boot_id": boot, "gpu_uuid": uuid, "gpu_index": gpu_index,
    "commit": commit, "source_manifest_sha256": source_sha,
}
if not (launcher / "complete.txt").is_file() or any(admission.get(k) != v for k, v in expected.items()):
    raise SystemExit("benchmark admission or successful exit is not bound to this device and source")
if (
    data.get("schema_version") != 1 or data.get("status") != "complete"
    or data.get("source_manifest_sha256") != source_sha
    or data.get("cuda_visible_devices") != uuid
    or data.get("model_id") != "facebook/vjepa2-vitl-fpc64-256"
    or data.get("model_revision") != "b3c1679b7c34d3255ef3547f27c7b226aefab26f"
):
    raise SystemExit("benchmark model, source, status or device differs")
identity = data["execution_identity"]
if any(identity.get(k) != v for k, v in {**expected, "source_commit": commit}.items()
       if k not in {"commit", "source_manifest_sha256"}):
    raise SystemExit("benchmark execution identity differs from its guarded admission")
producer = data["producer_file_sha256"]
files = {
    "src/cv_final_project/synthetic_cache_batch_benchmark.py",
    "src/cv_final_project/video/encoder.py",
    "src/cv_final_project/video/folder_cache.py",
}
if (set(producer) != files or any(hashlib.sha256(Path(file).read_bytes()).hexdigest() != producer[file]
                                  for file in files)
        or data["encoder_lock_sha256"] != hashlib.sha256(Path("encoder-cu128/uv.lock").read_bytes()).hexdigest()):
    raise SystemExit("benchmark producer code or runtime lock differs from the current checkout")
if data["tolerances"] != {
    "rtol": 1e-5, "atol": 2e-5, "max_absolute_difference": 1e-4, "min_cosine_similarity": 0.999999,
}:
    raise SystemExit("benchmark tolerances differ from the approved parity bounds")
profile = [row for row in data["profiles"] if row["clip_batch_size"] == int(batch)]
if len(profile) != 1 or profile[0]["status"] != "compatible":
    raise SystemExit("chosen clip batch has no compatible profile on this device")
for name in ("compared_to_previous_batch1", "compared_to_current_batch1"):
    metrics = profile[0][name]
    if (
        metrics.get("allclose") is not True
        or not 0 <= float(metrics["max_absolute_difference"]) <= 1e-4
        or not 0.999999 <= float(metrics["min_cosine_similarity"]) <= 1.000001
    ):
        raise SystemExit(f"chosen clip batch fails the independent parity bounds: {name}")
if require_fastest == "yes" and data["fastest_compatible_clip_batch_size"] != int(batch):
    raise SystemExit("chosen batch is not the fastest compatible GPU 2 profile")
speed = profile[0]["examples_per_second"]
peak = profile[0]["peak_cuda_reserved_bytes"]
if not math.isfinite(speed) or speed <= 0 or type(peak) is not int or peak <= 0:
    raise SystemExit("chosen profile lacks valid timing or memory evidence")
references = data["reference_npz_sha256"]
if len(references) < 8 or len(references) != len(data["sample_ids"]):
    raise SystemExit("benchmark has insufficient original-cache parity comparisons")
for index, expected in references.items():
    if not re.fullmatch(r"[0-9]{8}", index):
        raise SystemExit("invalid legacy reference index")
    old_file = Path(old) / "embeddings" / f"{index}.npz"
    if hashlib.sha256(old_file.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"legacy reference archive differs: {index}")
print(f"GPU {gpu_index} batch {batch} parity and admission passed.")
PY
}

check_benchmark "$gpu2_bench" "$gpu2_bench_sha" "$gpu2" 2 "$bench_commit" yes
mkdir -- "$work"
cp -- "$plan" "$work/reviewed-plan.json"
printf '%s  %s\n' "$plan_sha" "$work/reviewed-plan.json" | sha256sum --check --status
exec > >(tee "$work/resume.log") 2>&1
interrupted=0
trap 'interrupted=130' INT
trap 'interrupted=143' TERM
runtime=(uv run --project encoder-cu128 --locked --offline --no-sync python)
worker=encoder-cu128/cache_parallel_worker.sh
recover="$work/legacy-part"
shard0="$work/gpu0-part"
shard2="$work/gpu2-part"
smoke="$work/gpu0-qualification"

printf 'Original worker stopped with a nonzero exit; lead GPU lease was available. Recovering validated prefix on CPU.\n'
CUDA_VISIBLE_DEVICES='' "${runtime[@]}" -m cv_final_project.synthetic_cache_parallel recover \
    "$source" "$old" "$recover" --expected-source-sha256 "$source_sha"
prefix=$("$python" - "$recover/cache-pilot.json" "$source_sha" <<'PY'
import json
import sys
with open(sys.argv[1]) as handle:
    report = json.load(handle)
if (report.get("mode"), report.get("status"), report.get("source_manifest_sha256")) != ("recovery", "complete", sys.argv[2]):
    raise SystemExit("original cache recovery did not produce a completed part")
count = report["examples"]
if type(count) is not int or count <= 0:
    raise SystemExit("invalid original cache prefix count")
print(count)
PY
)
(( interrupted == 0 )) || exit "$interrupted"
(( prefix <= total - 2 )) || fail 'not enough remaining examples for two nonempty shards'
middle=$((prefix + (total - prefix + 1) / 2))

# Requalify GPU 0 on just singleton and the selected batch after the old lease
# releases. Nine records exercise a short final batch for all allowed batch sizes.
smoke_batches=(1)
(( batch == 1 )) || smoke_batches+=("$batch")
"$worker" benchmark 0 "$gpu0" "$commit" "$source_sha" "$smoke_timeout" "$source" "$smoke" \
    --reference-npz-dir "$old/embeddings" --count 9 --batches "${smoke_batches[@]}"
check_benchmark "$smoke/benchmark.json" '' "$gpu0" 0 "$commit" no
(( interrupted == 0 )) || exit "$interrupted"

wait_for_gpu0_idle() {
    local deadline=$((SECONDS + 30)) idle_samples=0 device index uuid memory_used utilization apps
    while (( SECONDS < deadline )); do
        (( interrupted == 0 )) || return "$interrupted"
        # Probe the same lease as the shard launcher without holding it across
        # samples. Another claimant or a compute process ends this attempt.
        flock --nonblock "$lock" true || fail 'GPU 0 lease was claimed after qualification'
        device=$(timeout 3s nvidia-smi -i "$gpu0" \
            --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits) \
            || fail 'GPU 0 identity or occupancy probe failed after qualification'
        [[ $device != *$'\n'* ]] || fail 'GPU 0 occupancy probe returned multiple devices'
        IFS=, read -r index uuid memory_used utilization <<<"${device//[[:space:]]/}"
        [[ $index == 0 && $uuid == "$gpu0" ]] || fail 'GPU 0 identity changed after qualification'
        [[ $memory_used =~ ^[0-9]+$ && $utilization =~ ^[0-9]+$ ]] \
            || fail 'GPU 0 occupancy readings unavailable after qualification'
        apps=$(timeout 3s nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory \
            --format=csv,noheader,nounits) || fail 'GPU compute process probe failed after qualification'
        if awk -F, -v gpu="$gpu0" '{gsub(/^[[:space:]]+|[[:space:]]+$/, "", $1)} $1 == gpu {found=1} END {exit !found}' <<<"$apps"; then
            fail 'GPU 0 has a compute process after qualification'
        fi
        if (( memory_used <= 64 && utilization == 0 )); then
            idle_samples=$((idle_samples + 1))
            if (( idle_samples == 2 )); then
                printf '%s GPU 0 settled after qualification (%s MiB, %s%%, no compute processes).\n' \
                    "$(date -u +%FT%TZ)" "$memory_used" "$utilization"
                return 0
            fi
        else
            idle_samples=0
            printf '%s Waiting for GPU 0 telemetry to settle (%s MiB, %s%%, no compute processes).\n' \
                "$(date -u +%FT%TZ)" "$memory_used" "$utilization"
        fi
        sleep 2
    done
    fail 'GPU 0 did not settle within the 30-second post-qualification window'
}

wait_for_gpu0_idle
(( interrupted == 0 )) || exit "$interrupted"

run_shard() {
    local index=$1 uuid=$2 budget=$3 part=$4 first=$5 stop=$6 rc=0
    "$worker" shard "$index" "$uuid" "$commit" "$source_sha" "$budget" "$source" "$part" \
        --start "$first" --stop "$stop" --clip-batch-size "$batch" || rc=$?
    printf '%s\n' "$rc" > "$work/gpu$index.exit.tmp"
    mv -- "$work/gpu$index.exit.tmp" "$work/gpu$index.exit"
    return "$rc"
}

wait_shard() {
    local pid=$1 exit_path=$2 rc=0
    while :; do
        rc=0
        wait "$pid" || rc=$?
        # Bash wait returns early on our trap. Never finalize while the child
        # may still own its lease or interrupt the other shard on failure.
        if (( interrupted != 0 )) && kill -0 "$pid" 2>/dev/null; then
            continue
        fi
        break
    done
    if [[ -f $exit_path ]]; then
        [[ $(<"$exit_path") == 0 ]] || return 1
    else
        # If the child itself was terminated, it could not write its receipt.
        # Preserve the actual wait status separately without inventing a receipt.
        printf '%s\n' "$rc" > "$exit_path.wait"
        return 1
    fi
}

printf 'Recovered %s; approved shards [%s,%s) on GPU 0 and [%s,%s) on GPU 2.\n' "$prefix" "$prefix" "$middle" "$middle" "$total"
run_shard 0 "$gpu0" "$timeout0" "$shard0" "$prefix" "$middle" &
pid0=$!
run_shard 2 "$gpu2" "$timeout2" "$shard2" "$middle" "$total" &
pid2=$!
rc0=0 rc2=0
wait_shard "$pid0" "$work/gpu0.exit" || rc0=$?
wait_shard "$pid2" "$work/gpu2.exit" || rc2=$?
(( interrupted == 0 )) || exit "$interrupted"
(( rc0 == 0 && rc2 == 0 )) || fail "one or more shards failed; see actual exit receipts under $work"
[[ $(git rev-parse HEAD) == "$commit" && -z $(git status --porcelain) ]] || fail 'checkout changed before merge'
[[ $boot_id == "$(cat /proc/sys/kernel/random/boot_id)" ]] || fail 'host boot changed before merge'
[[ -f $shard0.launcher/complete.txt && -f $shard2.launcher/complete.txt ]] || fail 'missing guarded completion receipt'
"$python" - "$shard0" "$shard2" "$gpu0" "$gpu2" "$prefix" "$middle" "$total" "$batch" <<'PY'
import json
from pathlib import Path
import sys

part0, part2, gpu0, gpu2, prefix, middle, total, batch = sys.argv[1:]
for part, gpu, start, stop in ((part0, gpu0, prefix, middle), (part2, gpu2, middle, total)):
    report = json.loads((Path(part) / "cache-pilot.json").read_bytes())
    expected = {
        "mode": "shard", "status": "complete", "gpu_uuid": gpu, "clip_batch_size": int(batch),
        "selection": {"start": int(start), "stop": int(stop), "split": None},
        "examples": int(stop) - int(start),
    }
    if any(report.get(key) != value for key, value in expected.items()):
        raise SystemExit(f"completed shard does not match its reviewed assignment: {part}")
PY
(( interrupted == 0 )) || exit "$interrupted"
CUDA_VISIBLE_DEVICES='' "${runtime[@]}" -m cv_final_project.synthetic_cache_parallel finalize \
    "$source" "$output" "$recover" "$shard0" "$shard2" \
    --expected-source-sha256 "$source_sha" --lead-gpu-uuid "$gpu0"
(( interrupted == 0 )) || exit "$interrupted"
[[ -f $output/embeddings/manifest.json && -f $output/cache-pilot.json ]] || fail 'merge did not publish both artifacts'
"$python" - "$output" "$source_sha" "$commit" "$boot_id" "$gpu0" "$gpu2" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

output, source_sha, commit, boot, gpu0, gpu2 = sys.argv[1:]
root = Path(output)
report = json.loads((root / "cache-pilot.json").read_bytes())
with (root / "embeddings/manifest.json").open("rb") as handle:
    manifest_sha = hashlib.file_digest(handle, "sha256").hexdigest()
expected = {
    "mode": "full", "status": "complete", "source_manifest_sha256": source_sha,
    "cache_manifest_sha256": manifest_sha, "source_commit": commit, "boot_id": boot,
    "gpu_uuid": gpu0, "worker_gpu_uuids": sorted((gpu0, gpu2)),
    "split_counts": {"train": 5000, "validation": 2500, "test": 2500},
}
if any(report.get(key) != value for key, value in expected.items()):
    raise SystemExit("finalized cache report does not certify the full reviewed replacement")
PY
(( interrupted == 0 )) || exit "$interrupted"
printf 'Replacement cache complete at %s. Training is a separate reviewed operation.\n' "$output"
