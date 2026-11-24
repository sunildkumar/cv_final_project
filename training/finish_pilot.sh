#!/usr/bin/env bash
# Continue the reviewed pilot after its already-started full cache worker exits.
set -euo pipefail

fail() { printf 'pilot continuation: %s\n' "$*" >&2; exit 1; }
[[ $# == 8 ]] || fail 'usage: finish_pilot.sh GPU_UUID TRAINING_COMMIT SOURCE_MANIFEST CACHE_ROOT CACHE_PID CACHE_EXIT_FILE FRESH_CAMPAIGN_ROOT WAIT_SECONDS'
gpu_uuid=$1
[[ $gpu_uuid =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || fail 'expected a physical GPU UUID'
[[ $(hostname -s) == floodcity ]] || fail 'this continuation is restricted to floodcity'
[[ $(git rev-parse --show-toplevel) == "$PWD" && -f training/uv.lock ]] || fail 'run from the training checkout root'
[[ $2 =~ ^[0-9a-f]{40}$ && $(git rev-parse HEAD) == "$2" && -z $(git status --porcelain) ]] || fail 'expected the clean reviewed training checkout'
[[ -n ${UV_PROJECT_ENVIRONMENT:-} && -x $UV_PROJECT_ENVIRONMENT/bin/python ]] || fail 'set UV_PROJECT_ENVIRONMENT to the prepared training venv'
[[ ${CV_PILOT_SOURCE_SHA256:-} =~ ^[0-9a-f]{64}$ ]] || fail 'set CV_PILOT_SOURCE_SHA256 to the approved source digest'
source=$(realpath -e -- "$3")
cache_root=$(realpath -e -- "$4")
[[ -f $source && -d $cache_root ]] || fail 'source manifest and launched cache root must exist'
cache_pid=$5
[[ $cache_pid =~ ^[1-9][0-9]*$ && $cache_pid != "$$" ]] || fail 'expected the full-cache parent PID'
cache_exit=$(realpath -m -- "$6")
campaign=$(realpath -m -- "$7")
[[ $campaign != "$cache_root" && $campaign != "$cache_root/"* ]] || fail 'campaign must be outside the cache directory'
source_root=$(dirname -- "$source")
[[ $campaign != "$source_root" && $campaign != "$source_root/"* ]] || fail 'campaign must be outside the source dataset'
[[ $8 =~ ^[1-9][0-9]*$ ]] || fail 'wait duration must be positive whole seconds'
wait_seconds=$8
mkdir -- "$campaign"

exec > >(tee "$campaign/continuation.log") 2>&1
stage=wait-cache
status() {
    printf '{"stage":"%s","state":"%s","exit_code":%s,"updated_utc":"%s"}\n' \
        "$stage" "$1" "$2" "$(date -u +%FT%TZ)" >"$campaign/status.tmp"
    mv -f -- "$campaign/status.tmp" "$campaign/status.json"
}
finish() {
    local result=$?
    trap - EXIT
    if (( result == 0 )); then status complete 0; else status failed "$result"; fi
    exit "$result"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
status running null

cache_alive() {
    local info state
    if ! IFS= read -r info 2>/dev/null <"/proc/$cache_pid/stat"; then
        return 1
    fi
    state=${info##*) }
    [[ ${state%% *} != Z ]]
}
lock="/run/lock/cv-final-project-${gpu_uuid}.lock"
[[ -f $lock ]] || fail 'expected the launched cache worker GPU lock file'
cache_report="$cache_root/cache-pilot.json"
cache_manifest="$cache_root/embeddings/manifest.json"
deadline=$((SECONDS + wait_seconds))
while :; do
    if [[ -f $cache_exit ]]; then
        cache_result=$(<"$cache_exit")
        [[ $cache_result =~ ^(0|[1-9][0-9]{0,2})$ && $cache_result -le 255 ]] || fail 'invalid cache exit status'
        [[ $cache_result == 0 ]] || fail "full cache worker exited with status $cache_result"
        if ! cache_alive; then
            [[ -f $cache_report && -f $cache_manifest ]] || fail 'successful cache exit is missing its report or manifest'
            if flock --nonblock "$lock" true; then
                break
            fi
        fi
    fi
    remaining=$((deadline - SECONDS))
    (( remaining > 0 )) || fail 'timed out waiting for cache completion and GPU lease release'
    completed=0
    if [[ -d $cache_root/embeddings ]]; then
        completed=$(find "$cache_root/embeddings" -maxdepth 1 -type f -name '*.npz' -printf '.' | wc -c)
    fi
    printf '%s waiting for cache PID %s and lease release (%s/10000 archives, %ss remaining)\n' \
        "$(date -u +%FT%TZ)" "$cache_pid" "$completed" "$remaining"
    sleep "$((remaining < 30 ? remaining : 30))"
done
lease_released_at=$(date -u +%FT%TZ)
boot_id=$(cat /proc/sys/kernel/random/boot_id)
[[ $(git rev-parse HEAD) == "$2" && -z $(git status --porcelain) ]] || fail 'training checkout changed while waiting'
stage=verify-cache
status running null

# The cache audit runs on CPU. Test metadata is bound here, but its NPZ values
# stay unopened until the reviewed launcher freezes all four selections.
export WANDB_MODE=offline WANDB_ENTITY=cv-final-project
unset WANDB_API_KEY
runtime=(uv run --project training --locked --offline --no-sync --extra cu128 python)
CUDA_VISIBLE_DEVICES='' "${runtime[@]}" - "$source" "$cache_manifest" "$cache_report" \
    "$campaign" "$2" "$gpu_uuid" "$boot_id" "$cache_pid" "$cache_exit" "$lease_released_at" \
    "$CV_PILOT_SOURCE_SHA256" "${CV_PILOT_CACHE_COMMIT:-}" <<'PY'
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

from cv_final_project import __file__ as package_file
from cv_final_project.synthetic_embedding_data import SyntheticEmbeddingDataset

(source, cache, evidence, campaign, commit, gpu_uuid, boot_id, cache_pid, cache_exit,
 released_at, expected_source_hash, expected_cache_commit) = sys.argv[1:]
source, cache, evidence, campaign, cache_exit = (
    Path(value).resolve(strict=True) for value in (source, cache, evidence, campaign, cache_exit)
)
counts = {"train": 5000, "validation": 2500, "test": 2500}
model_revision = "b3c1679b7c34d3255ef3547f27c7b226aefab26f"


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def manifest(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


verify(Path(package_file).resolve().is_relative_to(Path.cwd() / "src"),
       "prepared training environment does not use the reviewed checkout")
source_doc, source_hash = manifest(source)
cache_doc, cache_hash = manifest(cache)
cache_report, report_hash = manifest(evidence)
verify(source_hash == expected_source_hash, "source manifest differs from the approved digest")
cache_commit = cache_report.get("source_commit", "")
verify(isinstance(cache_commit, str) and re.fullmatch("[0-9a-f]{40}", cache_commit)
       and (not expected_cache_commit or cache_commit == expected_cache_commit),
       "cache producer commit differs from approval or is missing")
verify(all(cache_report.get(key) == value for key, value in {
    "mode": "full", "status": "complete", "source_manifest_sha256": source_hash,
    "cache_manifest_sha256": cache_hash, "split_counts": counts,
    "gpu_uuid": gpu_uuid, "boot_id": boot_id,
}.items()), "cache report does not certify this completed full cache on this device and boot")
verify(all(cache_doc.get(key) == value for key, value in {
    "source_manifest_sha256": source_hash, "embedding_width": 1024,
    "model_id": "facebook/vjepa2-vitl-fpc64-256", "model_revision": model_revision,
    "include_future": True,
}.items()) and "partial_benchmark" not in cache_doc, "cache is not the approved full V-JEPA cache")
for doc in (source_doc, cache_doc):
    verify(Counter(row["split"] for row in doc["records"]) == counts, "invalid full split inventory")


def verify_sample(sample, split):
    verify(sample["metadata"]["split"] == split
           and sample["observed_embeddings"].shape == (2, 1024)
           and sample["future_embeddings"].shape == (1, 1024), "invalid split or payload dimensions")


for split in ("train", "validation"):
    dataset = SyntheticEmbeddingDataset(source, cache, split=split, require_future=True)
    verify(len(dataset) == counts[split], f"invalid {split} loader count")
    for index in range(len(dataset)):
        verify_sample(dataset[index], split)
    print(f"Audited {len(dataset)} {split} payloads", flush=True)

for row in cache_doc["records"]:
    if row["split"] == "test":
        relative = Path(row["file"])
        resolved = (cache.parent / relative).resolve(strict=True)
        verify(not relative.is_absolute() and ".." not in relative.parts
               and resolved.is_relative_to(cache.parent) and resolved.is_file()
               and resolved.stat().st_size > 0, "missing or invalid held-out payload path")

plan = {
    "schema_version": 1, "expected_commit": commit,
    "training_lock_sha256": sha(Path("training/uv.lock")),
    "gpu_uuid": gpu_uuid, "boot_id": boot_id,
    "lease_release_receipt": f"{released_at}: full cache parent {cache_pid} exited, "
        f"status 0 ({cache_exit}, sha256={sha(cache_exit)}). Cache producer {cache_commit} on "
        f"{gpu_uuid}, boot {boot_id}, report sha256={report_hash}. Nonblocking GPU flock acquired then released.",
    "source_manifest": str(source), "source_manifest_sha256": source_hash,
    "cache_manifest": str(cache), "cache_manifest_sha256": cache_hash,
    "cache_source_commit": cache_commit, "cache_pilot_report": str(evidence),
    "cache_pilot_report_sha256": report_hash,
    "cache_model_revision": model_revision, "split_counts": counts,
    "output_root": str(campaign / "runs"), "minimum_free_bytes": 1024**3,
    "seed": 2026, "epochs": 20, "batch_size": 128, "learning_rate": 0.001, "aux_weight": 0.1,
    "num_workers": 2, "fit_timeout_seconds": 2700, "test_timeout_seconds": 600,
    "tracking": "offline", "wandb_project": "synthetic-forecasting",
}
path = campaign / "plan.json"
with path.open("x", encoding="utf-8") as handle:
    handle.write(json.dumps(plan, indent=2, allow_nan=False) + "\n")
path.chmod(0o444)
print("Full cache metadata and pre-fit train/validation payload audit passed.", flush=True)
PY

plan_hash=$(sha256sum "$campaign/plan.json")
plan_hash=${plan_hash%% *}
stage=fit-and-test
status running null
training/run_pilot.sh "$gpu_uuid" "$campaign/plan.json" "$plan_hash"
[[ -f $campaign/runs/complete.txt ]] || fail 'training launcher did not certify completion'

stage=verify-held-out-cache
status running null
CUDA_VISIBLE_DEVICES='' "${runtime[@]}" - "$source" "$cache_manifest" <<'PY'
import sys
from cv_final_project.synthetic_embedding_data import SyntheticEmbeddingDataset

dataset = SyntheticEmbeddingDataset(*sys.argv[1:], split="test", require_future=True)
if len(dataset) != 2500:
    raise ValueError("invalid test loader count")
for index in range(len(dataset)):
    sample = dataset[index]
    if (sample["metadata"]["split"] != "test" or sample["observed_embeddings"].shape != (2, 1024)
            or sample["future_embeddings"].shape != (1, 1024)):
        raise ValueError("invalid held-out split or payload dimensions")
print(f"Audited {len(dataset)} held-out payloads after all four evaluations.")
PY

stage=baseline
status running null
CUDA_VISIBLE_DEVICES='' timeout --kill-after=30s 30m "${runtime[@]}" \
    -m cv_final_project.synthetic_pilot_baselines --source-manifest "$source" \
    --split test --output "$campaign/baselines.json"

stage=report
status running null
CUDA_VISIBLE_DEVICES='' timeout --kill-after=30s 10m "${runtime[@]}" \
    -m cv_final_project.synthetic_pilot_report --run-root "$campaign/runs" \
    --source-manifest "$source" --cache-manifest "$cache_manifest" \
    --baseline-report "$campaign/baselines.json" --output "$campaign/report.md" \
    --plan-reference plan.json
printf 'Pilot report: %s\n' "$campaign/report.md"

stage=playback
status running null
CUDA_VISIBLE_DEVICES='' timeout --kill-after=30s 10m "${runtime[@]}" \
    -m cv_final_project.synthetic_pilot_playback --run-root "$campaign/runs" \
    --source-manifest "$source" --output "$campaign/playback"
