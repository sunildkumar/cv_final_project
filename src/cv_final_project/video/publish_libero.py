"""Publish a sealed LIBERO release and verify the immutable Hub revision."""

import argparse
import json
from pathlib import Path
import re

from .collection import (
    CollectionPlan, ReleaseScope, digest, release_repo_id, upload_release, validate_hf_release, write_json,
)


def verify_published_release(release, receipt, token):
    from datasets import load_dataset
    from huggingface_hub import hf_hub_download

    repo_id, revision = receipt["repo_id"], receipt["commit"]
    rows = [json.loads(line) for line in (release / "videos/metadata.jsonl").read_text().splitlines()]
    columns = ("episode_id", "task_id", "ever_success", "split_assignment", "video_sha256", "trajectory_sha256")
    expected = {tuple(row[key] for key in columns) for row in rows}
    published = load_dataset(repo_id, split="train", revision=revision, token=token)
    actual = {tuple(row[key] for key in columns) for row in published.select_columns(list(columns))}
    if len(published) != len(rows) or actual != expected:
        raise ValueError("Hub readback differs from the sealed episode inventory")

    def verify_file(name, sha256):
        path = hf_hub_download(
            repo_id, f'{receipt["release_path"]}/{name}', repo_type="dataset", revision=revision, token=token,
        )
        if digest(path) != sha256:
            raise ValueError(f"Hub readback checksum mismatch: {name}")

    verify_file("release-inventory.json", receipt["inventory_sha256"])
    samples = {}
    for row in rows:
        samples.setdefault((row["task_id"], row["ever_success"]), row)
    for row in samples.values():
        verify_file(f'videos/{row["file_name"]}', row["video_sha256"])
        verify_file(row["trajectory_file"], row["trajectory_sha256"])
    return {"rows": len(published), "sampled_videos": len(samples), "sampled_trajectories": len(samples)}


def publish(plan, release, receipt_path, *, scope=None):
    from huggingface_hub import HfApi, get_token

    release, receipt_path = Path(release).resolve(), Path(receipt_path).resolve()
    if receipt_path.is_relative_to(release):
        raise ValueError("save the upload receipt outside the sealed release")
    result = validate_hf_release(plan, release, scope=scope)
    release_id = plan.sha256 if scope is None else scope.sha256
    identity = {
        "repo_id": release_repo_id(plan, scope), "release_path": f"releases/{release_id}",
        "inventory_sha256": digest(release / "release-inventory.json"),
    }
    token = get_token()
    if receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if any(receipt.get(key) != value for key, value in identity.items()):
            raise ValueError("existing upload receipt belongs to a different release")
    else:
        if not token:
            raise RuntimeError("a Hugging Face login with destination write access is required")
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        published = upload_release(plan, release, scope=scope, api=HfApi(token=token))
        receipt = {**published, **identity, "verification": "pending"}
        write_json(receipt_path, receipt)
    if not re.fullmatch(r"[0-9a-f]{40}", receipt.get("commit", "")):
        raise ValueError("upload receipt needs an immutable Hub commit SHA")
    verification = verify_published_release(release, receipt, token)
    receipt.update(verification=verification, tasks=result["tasks"])
    write_json(receipt_path, receipt)
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--release-scope", type=Path)
    parser.add_argument("--receipt", required=True, type=Path, help="persistent JSON file outside the release")
    args = parser.parse_args(argv)
    plan = CollectionPlan.read(args.plan)
    scope = ReleaseScope.read(args.release_scope) if args.release_scope is not None else None
    print(json.dumps(publish(plan, args.release, args.receipt, scope=scope), indent=2))


if __name__ == "__main__":
    main()
