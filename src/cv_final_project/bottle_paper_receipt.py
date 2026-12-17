"""Create and finish one development-only receipt for the published spatial pair."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
import tempfile

import numpy as np

from .bottle_paper_intake import canonical_sha256, check_candidate
from .bottle_paper_preflight import DevelopmentFiles, MATCHED, ROOT, SEEDS
from .bottle_paper_spatial_replay import PREFLIGHT, PREFLIGHT_SHA

METHODS = ("direct", "transformer")
SCORER = Path("scripts/summarize-bottle-stream-seeds.py")
CANDIDATE = Path("docs/experiments/bottle-paper-07-candidate.json")
PROTOCOL = {
    "dev_only": True,
    "methods": list(METHODS),
    "seeds": list(SEEDS),
    "draws": 2000,
    "bootstrap_seed": 2026,
    "unit": "whole scene",
    "statistic": "mean paired seed macro-F1 difference",
    "percentiles": [2.5, 97.5],
}


def write_once(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"payload": data, "payload_sha256": canonical_sha256(data)}, stream,
                  sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def read_receipt(path):
    if path.is_symlink():
        raise ValueError("symlinked receipt")
    try:
        receipt = json.loads(path.read_text())
        if not isinstance(receipt, dict) or set(receipt) != {"payload", "payload_sha256"}:
            raise ValueError("invalid receipt envelope")
        if canonical_sha256(receipt["payload"]) != receipt["payload_sha256"]:
            raise ValueError("receipt checksum mismatch")
        return receipt["payload"]
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"missing or corrupt receipt: {path.name}") from exc


def require_resume(directory, identity):
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError("expected an existing development receipt directory")
    names = {file.name for file in directory.iterdir()}
    if names not in ({"started.json"}, {"started.json", "final.json"}):
        raise ValueError("missing or unexpected development receipt files")
    if read_receipt(directory / "started.json") != identity:
        raise ValueError("candidate, protocol, or archive identity differs")
    if "final.json" in names:
        ended = read_receipt(directory / "final.json")
        if (not isinstance(ended, dict) or set(ended) != {"identity", "result"}
                or ended["identity"] != identity or not isinstance(ended["result"], dict)):
            raise ValueError("invalid final receipt identity")
        raise ValueError("already finalized")


def finalize(directory, identity, result):
    require_resume(directory, identity)
    write_once(directory / "final.json", {"identity": identity, "result": result})


def evidence():
    candidate_bytes = CANDIDATE.read_bytes()
    candidate = json.loads(candidate_bytes)
    check_candidate(candidate)
    evaluation = candidate["evaluation"]
    if (evaluation["seeds"] != list(SEEDS)
            or evaluation["classes"] != ["continue", "fail", "complete"]
            or evaluation["undefined_class_f1"] != 0
            or evaluation["primary_metric"] != "mean seed-wise three-class window macro-F1"
            or evaluation["primary_contrast"] != ["matched_spatial_forecast_fresh_head", "matched_spatial_direct"]
            or evaluation["bootstrap"] != dict(unit="whole scene", shared_draws=2000, seed=2026,
                                                rng="numpy.default_rng", percentiles=[2.5, 97.5])):
        raise ValueError("candidate primary protocol is unsupported by this verifier")
    files = DevelopmentFiles(ROOT)
    prior = files.read(PREFLIGHT.relative_to(ROOT), PREFLIGHT_SHA)["files"]
    inputs = {}
    for method in METHODS:
        for seed in SEEDS:
            folder = f"{method}-{seed}"
            for filename in ("validation.npz", "results.json"):
                name = MATCHED / folder / filename
                expected = prior[str(name)]["sha256"]
                data = files.pin(name, expected).read_bytes()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"development archive changed during read: {name}")
                inputs[f"{folder}/{filename}"] = data
    identity = dict(schema_version=1, candidate_raw_sha256=hashlib.sha256(candidate_bytes).hexdigest(),
                    candidate_canonical_sha256=canonical_sha256(candidate), preflight_sha256=PREFLIGHT_SHA,
                    evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    scorer_sha256=hashlib.sha256(SCORER.read_bytes()).hexdigest(),
                    numpy=np.__version__, protocol=PROTOCOL, inputs=files.verified)
    return identity, inputs


def score(directory, inputs):
    with tempfile.TemporaryDirectory(prefix="development-score-", dir=directory.parent) as temp:
        root = Path(temp)
        for relative, data in inputs.items():
            path = root / relative
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(data)
        summary = runpy.run_path(str(SCORER))["summarize"](root, contrasts=(("transformer", "direct"),))
        with np.load(root / "direct-2026/validation.npz", allow_pickle=False) as archive:
            class_counts = np.bincount(archive["target"], minlength=3).tolist()
    primary = summary["paired_macro_f1_changes"]["transformer_vs_direct"]
    if ((summary["validation_windows"], summary["validation_scenes"], class_counts)
            != (1429, 30, [849, 352, 228])
            or [round(100 * primary[key], 2) for key in ("mean",)] != [-.39]
            or [round(100 * value, 2) for value in primary["ci95"]] != [-1.95, 1.21]):
        raise ValueError("primary scorer differs from the published validation result")
    return dict(validation_windows=1429, validation_scenes=30, archives=6,
                class_counts=class_counts, primary=primary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "finalize"))
    parser.add_argument("directory", type=Path, help="named receipt directory directly under outputs")
    args = parser.parse_args()
    directory = args.directory
    if directory.parent != Path("outputs") or directory.name.startswith(".") or directory.parent.is_symlink():
        parser.error("expected a visible directory directly under outputs")
    identity, inputs = evidence()
    if args.action == "start":
        directory.mkdir()
        write_once(directory / "started.json", identity)
    else:
        require_resume(directory, identity)
        finalize(directory, identity, score(directory, inputs))


if __name__ == "__main__":
    main()
