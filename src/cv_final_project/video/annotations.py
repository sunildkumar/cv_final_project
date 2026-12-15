"""Collect and review Gemini onset proposals for the audited Task 3 timeouts."""

import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, ROUND_CEILING
import fcntl
from http.client import HTTPException
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import av

from .collection import digest, write_json

MODEL = "google/gemini-3.8-flash"
PROMPT = """You are annotating a robotic manipulation trajectory. The robot's goal is to place the black bowl inside the bottom drawer and close the drawer.
Watch the entire video. Determine whether the robot successfully completes the task. If it fails, identify the earliest timestamp at which the execution breakdown that leads to failure becomes visually observable. Ignore temporary mistakes followed by recovery. If no clear failure onset is identifiable, indicate ambiguity with a null onset. Do not infer an earlier time solely from hindsight. Use elapsed seconds from the start of this 20 fps video. Return only JSON with outcome (success, failure, or ambiguous), onset (number of seconds or null), evidence (one concise sentence describing the visible event), confidence (low, medium, or high)."""
SPLITS = {"test": range(170, 200), "validation": range(140, 170), "train": range(140)}
RESERVE = Decimal("0.05")


def read(path):
    return json.loads(path.read_text())


def relative(row):
    return row["episode_id"].split("/", 1)[1]


def identifier(row):
    prefix = "" if row["episode_id"].startswith("task3/") else "moderate-"
    return prefix + relative(row).replace("/", "-")


def inventory(production, root):
    rows = []
    for path in sorted(production.glob("scene-*/attempt-*/receipt.json")):
        row = read(path)
        if row["stop_reason"] == "environment_time_limit":
            rows.append({key: row[key] for key in (
                "episode_id", "split", "scene_id", "video_sha256", "frames", "fps", "stop_reason"
            )})
    rows.sort(key=lambda row: (list(SPLITS).index(row["split"]), row["episode_id"]))
    write_json(root / "sample.json", rows)
    (root / "files.txt").write_text("".join(relative(row) + "/episode.mp4\n" for row in rows))


def validate_inventory(root):
    rows = read(root / "sample.json")
    if Counter(r["split"] for r in rows) != {"test": 50, "validation": 49, "train": 227}:
        raise ValueError("expected the complete audited timeout inventory")
    if len({identifier(r) for r in rows}) != len(rows):
        raise ValueError("duplicate episode")
    for row in rows:
        scene = row["scene_id"]
        prefix = f"task3/scene-{scene:04d}/attempt-"
        if (scene not in SPLITS[row["split"]] or row["stop_reason"] != "environment_time_limit"
                or row["episode_id"] not in {prefix + str(i) for i in range(5)}
                or (row["frames"], row["fps"]) != (521, 20)):
            raise ValueError(f"invalid episode {row}")
        path = root / "raw" / relative(row) / "episode.mp4"
        if digest(path) != row["video_sha256"]:
            raise ValueError(f"video mismatch {path}")
        with av.open(str(path)) as video:
            stream = video.streams.video[0]
            if stream.frames != 521 or stream.average_rate != 20:
                raise ValueError(f"invalid timing {path}")
    return rows


def reuse(root, rows, prior):
    """Copy exact original result bytes only when their source video matches."""
    folder = root / "results"
    folder.mkdir(exist_ok=True)
    for row in rows:
        key = identifier(row)
        source = prior / "results" / f"{key}.json"
        if not source.exists():
            continue
        if digest(prior / "raw" / relative(row) / "episode.mp4") != row["video_sha256"]:
            raise ValueError(f"historical video mismatch for {key}")
        original = read(source)
        if original["id"] != key:
            raise ValueError(f"historical identity mismatch for {key}")
        normalized(original)
        destination = folder / source.name
        if destination.exists():
            if digest(destination) != digest(source):
                raise ValueError(f"conflicting historical result for {key}")
        else:
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(source.read_bytes())
            temporary.replace(destination)


def frame_at(seconds):
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or not 0 <= seconds <= 26:
        raise ValueError("invalid timestamp")
    return int((Decimal(str(seconds)) * 20).to_integral_value(rounding=ROUND_CEILING))


def normalized(answer):
    outcome = answer["outcome"]
    confidence = answer["confidence"]
    evidence = answer["evidence"]
    onset = answer["onset"]
    if outcome not in ("success", "failure", "ambiguous") or confidence not in ("low", "medium", "high"):
        raise ValueError("invalid outcome or confidence")
    if onset is not None and (not isinstance(evidence, str) or not evidence.strip()):
        raise ValueError("missing evidence")
    if onset is not None and outcome != "failure":
        raise ValueError("contradictory onset")
    return dict(outcome=outcome, confidence=confidence, evidence=evidence, onset=onset,
                onset_frame=None if onset is None else frame_at(onset))


def request(root, row):
    key = identifier(row)
    receipt = root / "responses" / f"{key}.json"
    pending = receipt.with_suffix(".pending")
    if receipt.exists() or pending.exists():
        return
    raw = (root / "raw" / relative(row) / "episode.mp4").read_bytes()
    url = "data:video/mp4;base64," + base64.b64encode(raw).decode()
    content = [dict(type="text", text=PROMPT), dict(type="video_url", video_url=dict(url=url))]
    payload = dict(model=MODEL, max_tokens=1800, response_format={"type": "json_object"},
                   messages=[dict(role="user", content=content)])
    req = Request("https://openrouter.ai/api/v1/chat/completions", json.dumps(payload).encode(),
                  {"Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                   "Content-Type": "application/json"})
    pending.touch(exist_ok=False)
    start = time.monotonic()
    try:
        with urlopen(req, timeout=150) as response:
            result = json.load(response)
        write_json(receipt, dict(response=result, elapsed=time.monotonic() - start))
    except HTTPError as error:
        if error.code in (401, 402, 403, 429):
            pending.unlink()
            raise
        # A failed attempt remains visible for manual review. Never rebill it.
        write_json(receipt, dict(error=f"HTTP {error.code}"))
    except (OSError, ValueError, HTTPException):
        print(key, "unknown request outcome, retaining budget reservation", flush=True)
        return
    pending.unlink()


def remaining_credit():
    def get(endpoint):
        req = Request("https://openrouter.ai/api/v1/"+endpoint,
                      headers={"Authorization":"Bearer "+os.environ["OPENROUTER_API_KEY"]})
        with urlopen(req,timeout=30) as response:
            return json.load(response,parse_float=Decimal)["data"]
    account = get("credits")
    balance = account["total_credits"]-account["total_usage"]
    key = get("key")["limit_remaining"]
    return min(balance,key) if key is not None else balance


def annotate(root, rows, budget, *, live_credit=False, floor=Decimal("1"), workers=5):
    """Account for paid responses and unresolved requests before every batch."""
    folder = root / "responses"
    folder.mkdir(exist_ok=True)
    with (root / ".lock").open("a") as guard, ThreadPoolExecutor(workers) as pool:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        todo = [r for r in rows if not (root / "results" / f"{identifier(r)}.json").exists()
                and not (folder / f"{identifier(r)}.json").exists()
                and not (folder / f"{identifier(r)}.pending").exists()]
        while todo:
            spent = RESERVE * len(list(folder.glob("*.pending")))
            for path in folder.glob("*.json"):
                usage = read(path).get("response", {}).get("usage", {})
                spent += Decimal(str(usage.get("cost", RESERVE)))
            allowance = budget - spent
            if live_credit:
                remaining = remaining_credit()
                pending = RESERVE * len(list(folder.glob("*.pending")))
                allowance = min(allowance, remaining - floor - pending)
                print("available USD before reserve", remaining, flush=True)
            size = min(workers, int(allowance / RESERVE))
            if size < 1:
                raise RuntimeError("budget reservation exhausted")
            print("accounted USD", spent, "remaining", len(todo), flush=True)
            list(pool.map(lambda row: request(root, row), todo[:size]))
            todo = todo[size:]


def proposal(root, row):
    key = identifier(row)
    receipt = root / "responses" / f"{key}.json"
    historical = root / "results" / f"{key}.json"
    if not (receipt.exists() or historical.exists() or receipt.with_suffix(".pending").exists()):
        raise ValueError(f"no attempt for {key}")
    cost = None
    try:
        if receipt.exists():
            response = read(receipt)["response"]
            cost = response["usage"]["cost"]
            answer = json.loads(response["choices"][0]["message"]["content"])
        else:
            answer = read(historical)
            if answer["id"] != key:
                raise ValueError("historical identity mismatch")
            cost = answer["cost"]
        label = normalized(answer)
    except (OSError, KeyError, TypeError, IndexError, ValueError):
        label = dict(outcome="ambiguous", confidence="low", onset=None, onset_frame=None,
                     evidence="Response unavailable or invalid. Review the full recording.")
    return dict(row, **label, id=key, video="raw/" + relative(row) + "/episode.mp4",
                cost=cost, source="gemini")


def immutable_jsonl(path, rows):
    content = "".join(json.dumps(row, allow_nan=False) + "\n" for row in rows)
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"refusing to replace existing labels: {path}")
        return
    temporary = path.with_suffix(".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def export(root, rows, *, labels=None):
    labels = [proposal(root, row) for row in rows] if labels is None else labels
    unresolved = [r for r in labels if r["onset"] is None]
    immutable_jsonl(root / "labels.jsonl", labels)
    template = (Path(__file__).resolve().parents[3] / "scripts/task3-review.html").read_text()
    (root / "index.html").write_text(template)
    manual = template.replace('src="data.js"', 'src="manual.js"').replace(
        "Task 3 · Rollout review", "Task 3 · Unresolved onsets").replace(
        '<button id="accept">', '<button id="accept" hidden>')
    (root / "manual.html").write_text(manual)
    for name, items in (("data.js", labels), ("manual.js", unresolved)):
        (root / name).write_text("window.rows = " + json.dumps(items, indent=2) + ";")
    print("Unresolved by split", Counter(r["split"] for r in unresolved))


def apply_reviews(labels, paths):
    by_id = {r["id"]: r for r in labels}
    decisions = {}
    for path in paths:
        for item in read(path):
            key = item["id"]
            row = by_id[key]
            if item.get("video_sha256", row["video_sha256"]) != row["video_sha256"]:
                raise ValueError(f"review video mismatch for {key}")
            review = item.get("review") or {}
            decision = review.get("decision")
            if decision is None:
                continue
            frame = review.get("frame")
            if decision == "correct":
                if type(frame) is not int or not 0 <= frame <= 520 or review.get("onset") != frame / 20:
                    raise ValueError(f"invalid correction for {key}")
                onset = frame / 20
            elif decision == "accept":
                onset = row["onset"]
                if review.get("onset") != onset:
                    raise ValueError(f"accepted timestamp mismatch for {key}")
            elif decision in ("none", "ambiguous"):
                onset = None
            else:
                raise ValueError(f"unknown review decision for {key}")
            if key in decisions and decisions[key][:2] != (decision, onset):
                raise ValueError(f"conflicting decisions for {key}")
            decisions[key] = decision, onset, review
    merged = []
    for row in labels:
        if row["id"] not in decisions:
            merged.append(row)
            continue
        decision, onset, review = decisions[row["id"]]
        gemini = {k: row[k] for k in ("outcome", "confidence", "evidence", "onset", "onset_frame")}
        merged.append(dict(row, source="human", review=review, gemini=gemini, onset=onset,
                           onset_frame=None if onset is None else frame_at(onset),
                           outcome="ambiguous" if onset is None else "failure",
                           confidence=None, evidence=review.get("notes", "")))
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("inventory").add_argument("production", type=Path)
    commands.add_parser("reuse").add_argument("prior", type=Path)
    commands.add_parser("annotate").add_argument("--budget", type=Decimal, required=True)
    commands.add_parser("export")
    review = commands.add_parser("review")
    review.add_argument("paths", nargs="+", type=Path)
    review.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    root.mkdir(parents=True, exist_ok=True)
    if args.command == "inventory":
        inventory(args.production, root)
    elif args.command == "reuse":
        reuse(root, validate_inventory(root), args.prior)
    elif args.command == "annotate":
        annotate(root, validate_inventory(root), args.budget)
    elif args.command == "export":
        export(root, validate_inventory(root))
    else:
        labels = [json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()]
        immutable_jsonl(args.output, apply_reviews(labels, args.paths))


if __name__ == "__main__":
    main()
