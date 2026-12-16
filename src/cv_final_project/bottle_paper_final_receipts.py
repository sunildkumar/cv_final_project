"""Bind completed PAPER-05/05a and PAPER-01/01a development evidence."""

import argparse
import json
from pathlib import Path
import subprocess

from .bottle_paper_preflight import (
    CONTROLS, INDEX_SHA, LABELS_SHA, QWEN, QWEN_MANIFEST_SHA, ROOT, SEEDS,
    DevelopmentFiles, cohort, match_archive,
)

CONTROL_PR = "ceee5393a2cd393f6491f9a0b519a5bfd2ccb1ec"
CONTROL_SOURCE = "37829dea3df0ca8fb44b5bfe0968a366bc40637f"
CONTROL_SUMMARY_SOURCE = "b4fba74720eefbb5762c77f9c4ce0f0afed149a5"
QWEN_PR = "b8003db"
QWEN_SOURCE = "ed838052b5150bd60444fe44c5135cecbfff84de"
QWEN_SCORER = "f75fca934b10486dc49c33bc1eecc4fe9b837c81"
QWEN_SUMMARY_SHA = "5aff3642887678f1f5c65fc5b7027af10762c6e830e17eb9383fdaa92d3b3acd"
QWEN_PROMPT_SHA = "a3a70ea7fe5cfcb334e67d7767168b97c268439f99650608e7976ea6d147bd2b"
QWEN_ARMS = (
    ("0.8B", "video", "gpu3-0.8B-video-val-01", "2fc06364715b967f1860aea9cf38778875588b17"),
    ("2B", "video", "gpu3-2B-video-val-01", "15852e8c16360a2fea060d615a32b45270f8a8fc"),
    ("4B", "video", "gpu1-4B-video-val-02", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    ("9B", "video", "gpu3-9B-video-val-01", "c202236235762e1c871ad0ccb60c8ee5ba337b9a"),
    ("27B", "video", "gpu3-27B-video-val-01", "81a287ca484a5e71148f5beb7f367bb5286d70f9"),
    ("4B", "image", "gpu1-4B-image-val-01", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
)


def bind_controls(files, meta):
    for filename in ("summary-latest.json", "audit-latest.json", "summary-budget.json",
                     "audit-budget.json", "audit-normalization.log"):
        files.pin(CONTROLS / filename)
    for kind, checkpoint in (
        ("clip-current", "current.pt"), ("latest-current", "current.pt"),
        ("clip-direct", "direct.pt"), ("latest-direct", "direct.pt"),
        ("direct-budget", "selected.pt"), ("forecast-budget", "selected.pt"),
    ):
        for seed in SEEDS:
            folder = CONTROLS / f"{kind}-{seed}"
            config = files.read(folder / "config.json")
            if config["git"] != CONTROL_SOURCE or config["seed"] != seed:
                raise ValueError(f"incorrect archived source or seed: {folder}")
            for name in ("results.json", checkpoint):
                files.pin(folder / name)
            if checkpoint != "current.pt":
                files.pin(folder / "normalization.npz")
            with files.array(folder / "validation.npz") as archive:
                match_archive(archive, meta)
    counts = []
    for shard in (0, 1):
        folder = CONTROLS / f"extract-{shard}"
        receipt = files.read(folder / "cache.json")
        if (receipt["pooled_index_sha256"] != INDEX_SHA or receipt["labels_sha256"] != LABELS_SHA
                or receipt["shard"] != shard or not files.pin(folder / "finish").read_text().startswith("exit=0 ")):
            raise ValueError("incorrect repeated-frame extraction receipt")
        files.pin(folder / "positions.npy", receipt["positions_sha256"])
        counts.append(receipt["windows"])
    if sum(counts) != 34472:
        raise ValueError("repeated-frame extraction count differs")
    return counts


def bind_qwen(files):
    files.pin(QWEN / "summary-all/summary.json", QWEN_SUMMARY_SHA)
    files.pin(QWEN / "inputs/validation.json", QWEN_MANIFEST_SHA)
    for name in ("runtime-freeze.txt", "label-tokens.json", "grammar-audit.json",
                 "summary-all/4B-video-image.jsonl", "summary-all/scene-draws.npz"):
        files.pin(QWEN / name)
    for size, mode, directory, revision in QWEN_ARMS:
        folder = QWEN / directory / "result"
        provenance = files.read(folder / "provenance.json")
        expected = dict(checkpoint=f"Qwen/Qwen3.5-{size}", revision=revision, mode=mode,
                        source=QWEN_SOURCE, manifest_sha256=QWEN_MANIFEST_SHA,
                        prompt_sha256=QWEN_PROMPT_SHA, dtype="torch.bfloat16",
                        seed=2026, temperature=0, max_tokens=8, timeout_s=180, retried_requests=0)
        if any(provenance[key] != value for key, value in expected.items()):
            raise ValueError(f"incorrect Qwen runner provenance: {folder}")
        finish = files.read(folder / "finish.json")
        if tuple(finish[key] for key in ("valid", "invalid", "timeout")) != (1429, 0, 0):
            raise ValueError(f"incomplete Qwen validation ledger: {folder}")
        files.pin(folder / "responses.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    files = DevelopmentFiles(ROOT)
    _, _, _, _, meta, _, _ = cohort(files)
    shards = bind_controls(files, meta)
    bind_qwen(files)
    receipt = dict(scope="archived development evidence only", validation_windows=len(meta["row"]),
                   verifier_source=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   controls=dict(pr_head=CONTROL_PR, fit_source=CONTROL_SOURCE,
                                 summary_source=CONTROL_SUMMARY_SOURCE, extraction_counts=shards),
                   qwen=dict(pr_head=QWEN_PR, inference_source=QWEN_SOURCE, scorer_source=QWEN_SCORER),
                   files=files.verified)
    with args.output.open("x") as stream:
        json.dump(receipt, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
