"""Fail-closed metadata intake for PAPER-07 development qualification."""

import hashlib
import json


def canonical_sha256(value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def check_candidate(candidate):
    """Reject release state before any artifact lookup or media read."""
    if (not isinstance(candidate, dict) or type(candidate.get("schema_version")) is not int or candidate["schema_version"] != 1
            or candidate.get("status") != "prerelease_candidate"
            or candidate.get("qualification_role") != "development"
            or candidate.get("release") != {"fresh": "withheld", "old_test": "sealed", "authorization": None}):
        raise ValueError("expected an unreleased development qualification candidate")


def bind_development_samples(envelope, pooled, labels_sha256, plan_sha256, index_sha256):
    """Match already inspected metadata against a verified development index.

    All paths and payload reads remain outside this function. A caller cannot
    confer a role by supplying a pathname or by omitting a row's split.
    """
    if (not isinstance(envelope, dict) or type(envelope.get("schema_version")) is not int or envelope["schema_version"] != 1
            or envelope.get("role") != "development"):
        raise ValueError("development is the only supported intake role")
    if (envelope.get("labels_sha256"), envelope.get("plan_sha256"),
            envelope.get("index_sha256")) != (labels_sha256, plan_sha256, index_sha256):
        raise ValueError("development artifact identity mismatch")
    if pooled.get("plan_sha256") != plan_sha256:
        raise ValueError("development plan and pooled index differ")
    register = {}
    for episode in pooled["episodes"]:
        key = episode["episode_id"]
        if episode["split"] not in ("train", "validation") or key in register:
            raise ValueError("non-development or duplicate pooled episode")
        register[key] = episode
    samples = envelope.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("expected a nonempty development sample list")
    seen = set()
    for sample in samples:
        if not isinstance(sample, dict) or set(sample) != {"episode", "split", "start", "end"}:
            raise ValueError("invalid development sample fields")
        key = sample["episode"]
        if not isinstance(key, str) or key not in register:
            raise ValueError("unregistered development episode")
        episode = register[key]
        if sample["split"] not in ("train", "validation") or sample["split"] != episode["split"]:
            raise ValueError("non-development or mismatched sample split")
        start, end = sample["start"], sample["end"]
        if (type(start) is not int or type(end) is not int or start < 0 or end - start != 15
                or end not in episode["ends"]):
            raise ValueError("sample must use an exact 16-frame causal endpoint")
        if (key, end) in seen:
            raise ValueError("duplicate development sample")
        seen.add((key, end))
    return register
