"""Validate and identify opt-in width/depth plans for LIBERO validation fits."""

import hashlib
import json
from pathlib import Path
import re

from .libero_protocol import MODELS


def read_capacity_plan(path, protocol, protocol_sha256):
    if path is None:
        return None
    raw = Path(path).read_bytes()
    plan = json.loads(raw)
    fields = {"schema_version", "variant", "protocol_sha256", "model_sizes", "monitor_every", "basis"}
    if (not isinstance(plan, dict) or set(plan) != fields
            or type(plan["schema_version"]) is not int or plan["schema_version"] != 1):
        raise ValueError("expected a complete schema-version-1 capacity plan")
    if plan["protocol_sha256"] != protocol_sha256:
        raise ValueError("capacity plan must match the frozen dataset protocol")
    if not isinstance(plan["variant"], str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", plan["variant"]):
        raise ValueError("capacity variant must be a lowercase slug")
    if not isinstance(plan["basis"], str) or not plan["basis"].strip():
        raise ValueError("capacity plan must record its validation evidence or control purpose")
    if type(plan["monitor_every"]) is not int or plan["monitor_every"] < 1:
        raise ValueError("training monitoring cadence must be a positive integer")
    sizes = protocol["model_sizes"] if plan["model_sizes"] == "current" else plan["model_sizes"]
    if (not isinstance(sizes, dict) or set(sizes) != set(MODELS)
            or any(not isinstance(pair, list) or len(pair) != 2
                   or any(type(value) is not int or value < 1 for value in pair) for pair in sizes.values())):
        raise ValueError("capacity model_sizes must be 'current' or give [width, depth] for every model")
    if sizes["causal_gru"] != sizes["future_embedding_gru"]:
        raise ValueError("plain and auxiliary GRUs must share one backbone width/depth")
    if sizes["causal_transformer"][0] % 4:
        raise ValueError("transformer width must be divisible by four attention heads")
    return {**plan, "model_sizes": sizes, "sha256": hashlib.sha256(raw).hexdigest()}


def capacity_root(output, capacity):
    output = Path(output)
    if capacity is not None:
        return output / "capacity" / f'{capacity["variant"]}-{capacity["sha256"][:12]}'
    return output
