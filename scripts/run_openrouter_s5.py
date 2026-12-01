"""Resumable, free-only OpenRouter evaluation of the S5 synthetic test split."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import re
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from cv_final_project.synthetic import MotionDataset
from cv_final_project.synthetic_video import paired_motion_config

API = "https://openrouter.ai/api/v1"
MODELS = {
    "super-vl": "nvidia/nemotron-3.5-super-vl:free",
    "nano-omni": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
}
PROMPT = (
    "The video shows a single moving white shape on an 80 by 80 pixel canvas, with "
    "73 frames at 9 frames per second and the final observed frame at t=8.0 seconds. "
    "Predict the center of the shape exactly 3.0 seconds after the final observed frame. "
    "Use continuous pixel coordinates on the original canvas, with (0,0) at the "
    "top left, x increasing to the right and y increasing downward. "
    'Return just a JSON object with numeric keys "x" and "y" as your final answer.'
)
REASONING_CAP = 4096
COMPLETION_CAP = 8192
REQUEST_INTERVAL = 3.2
CONCURRENCY = 12


def write_json(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def get_json(path, key=None):
    headers = {"Authorization": "Bearer " + key} if key else {}
    with urlopen(Request(API + path, headers=headers), timeout=20) as response:
        return json.load(response)["data"]


def free_quota(key):
    routes = {row["id"]: row for row in get_json("/models?input_modalities=video")}
    for model in MODELS.values():
        prices = routes.get(model, {}).get("pricing", {})
        if not {"prompt", "completion"} <= prices.keys() or any(
            float(price) != 0 for price in prices.values() if price is not None
        ):
            raise RuntimeError(f"Explicitly free video route unavailable: {model}")
    return get_json("/key", key)["free_model_daily_requests"]["remaining"]


def prepare_clip(directory, dataset, index):
    path = directory / f"{index:06d}.mp4"
    metadata = path.with_suffix(".json")
    if metadata.exists():
        record = json.loads(metadata.read_text())
        if sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise RuntimeError(f"Clip hash mismatch: {path}")
        return record
    sample = dataset[index]
    pending = path.with_suffix(".tmp.mp4")
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "rawvideo", "-pixel_format",
         "gray", "-video_size", "80x80", "-framerate", "9", "-i", "-", "-an",
         "-c:v", "libx264", "-crf", "0", "-pix_fmt", "yuv420p", "-movflags",
         "+faststart", str(pending)],
        input=sample.frames.tobytes(), check=True,
    )
    probe = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height,r_frame_rate,nb_frames",
         "-of", "json", str(pending)],
        text=True,
    )
    if json.loads(probe)["streams"] != [
        {"width": 80, "height": 80, "r_frame_rate": "9/1", "nb_frames": "73"}
    ]:
        raise RuntimeError(f"Unexpected observed clip: {path}")
    pending.replace(path)
    record = {
        "sample_id": sample.sample_id,
        "target_xy": sample.target_positions[0].tolist(),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    write_json(metadata, record)
    return record


def score(payload, target):
    choices = payload.get("choices") or []
    if not choices:
        return {"prediction": None, "error_px": None, "finish_reason": None}
    choice = choices[0]
    text = choice.get("message", {}).get("content") or ""
    if isinstance(text, str):
        text = re.sub(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", r"\1", text, flags=re.S | re.I)
        try:
            obj = json.loads(text)
            xy = [obj["x"], obj["y"]]
            if all(type(x) in (int, float) and math.isfinite(x) for x in xy):
                return {"prediction": xy, "error_px": math.dist(xy, target),
                        "finish_reason": choice.get("finish_reason")}
        except (ValueError, OverflowError, KeyError, TypeError):
            pass
    return {"prediction": None, "error_px": None, "finish_reason": choice.get("finish_reason")}


def infer(key, model, path, record):
    video = base64.b64encode(path.read_bytes()).decode("ascii")
    data = {
        "model": model,
        "max_tokens": COMPLETION_CAP,
        "reasoning": {"max_tokens": REASONING_CAP},
        "provider": {"allow_fallbacks": False},
        "store": False,
        "stream": False,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": PROMPT},
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + video}},
        ]}],
    }
    request = Request(
        API + "/chat/completions", data=json.dumps(data).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    started = time.monotonic()
    retry_after = ""
    try:
        with urlopen(request, timeout=120) as response:
            status, payload = response.status, json.load(response)
    except HTTPError as error:
        status = error.code
        retry_after = error.headers.get("Retry-After", "")
        try:
            payload = json.load(error)
        except ValueError:
            payload = {"error": {"message": "Non-JSON HTTP error"}}
    except (URLError, OSError, ValueError) as error:
        status, payload = 0, {"error": {"message": type(error).__name__}}
    if status == 200 and isinstance(payload.get("error"), dict):
        status = payload["error"].get("code", status)
    return {
        **record, "model": model, "status": status, "retry_after": retry_after,
        "seconds": time.monotonic() - started, "response": payload,
        **score(payload, record["target_xy"]),
    }


def run(root, dataset, key):
    clips = root / "clips"
    results = root / "results"
    attempts = root / "attempts"
    for directory in (clips, results, attempts):
        directory.mkdir(exist_ok=True)
    order = list(range(len(dataset)))
    random.Random(42).shuffle(order)
    queue = [(index, name) for index in order for name in MODELS]
    quota = 0
    quota_checked_at = -math.inf
    next_send = time.monotonic()
    cooldown_until = 0
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        in_flight = {}
        while queue or in_flight:
            for future in [job for job in in_flight if job.done()]:
                index, name = in_flight.pop(future)
                row = future.result()
                stem = f"{index:06d}-{name}"
                status = row["status"]
                cost = (row["response"].get("usage") or {}).get("cost")
                response_model = row["response"].get("model")
                if (cost not in (0, None) or
                        (status == 200 and response_model != MODELS[name])):
                    write_json(attempts / f"{stem}-unexpected-route.json", row)
                    raise RuntimeError(f"Unexpected route or charge for {stem}")
                if status == 200:
                    write_json(results / f"{stem}.json", row)
                    print(stem, "scored" if row["error_px"] is not None else "unscored",
                          row["finish_reason"], flush=True)
                elif status == 429 or status == 0 or isinstance(status, int) and status >= 500:
                    previous = list(attempts.glob(f"{stem}-*.json"))
                    write_json(attempts / f"{stem}-{len(previous) + 1:03d}.json", row)
                    source = (row["response"].get("error", {}).get("metadata") or {}).get("limit_source")
                    print(stem, "transient", status, source, flush=True)
                    if status == 429:
                        quota = 0
                        delay = row["retry_after"]
                        cooldown_until = max(cooldown_until, time.monotonic() +
                                             (max(60, int(delay)) if delay.isdecimal() else 60))
                    if len(previous) >= 4:
                        write_json(results / f"{stem}.json", row)
                    else:
                        queue.append((index, name))
                else:
                    write_json(attempts / f"{stem}-blocked.json", row)
                    raise RuntimeError(f"Request rejected for {stem} with status {status}")

            if queue and not in_flight and time.monotonic() >= cooldown_until and (
                quota == 0 or time.monotonic() - quota_checked_at >= 300
            ):
                try:
                    quota = free_quota(key)
                except OSError as error:
                    if isinstance(error, HTTPError) and error.code in (401, 403):
                        raise
                    print("Quota check unavailable, retrying in 60 seconds", flush=True)
                    cooldown_until = time.monotonic() + 60
                    continue
                quota_checked_at = time.monotonic()
                print("Free requests remaining:", quota, flush=True)
                if quota == 0:
                    cooldown_until = time.monotonic() + 300
            if (queue and quota > 0 and len(in_flight) < CONCURRENCY and
                    time.monotonic() >= max(next_send, cooldown_until) and
                    time.monotonic() - quota_checked_at < 300):
                index, name = queue.pop(0)
                if (results / f"{index:06d}-{name}.json").exists():
                    continue
                path = clips / f"{index:06d}.mp4"
                record = prepare_clip(clips, dataset, index)
                future = executor.submit(infer, key, MODELS[name], path, record)
                in_flight[future] = (index, name)
                next_send = time.monotonic() + REQUEST_INTERVAL
                quota -= 1
                continue
            if in_flight:
                wait(in_flight, timeout=1, return_when=FIRST_COMPLETED)
            elif queue:
                time.sleep(min(30, max(0.2, max(next_send, cooldown_until) - time.monotonic())))
    for name, model in MODELS.items():
        rows = [json.loads(path.read_text()) for path in sorted(results.glob(f"*-{name}.json"))]
        errors = {row["sample_id"]: row["error_px"] for row in rows if row["error_px"] is not None}
        write_json(root / f"summary-{name}.json", {
            "model": model, "test_examples": len(dataset), "completed_requests": len(rows),
            "scored_predictions": len(errors),
            "mean_error_px": sum(errors.values()) / len(errors) if errors else None,
            "scored_errors_px": errors,
        })
    print("Full test sweep finished", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = paired_motion_config(json.loads(Path("configs/motion-acceleration-pilot.json").read_text()))
    dataset = MotionDataset(config, "test")
    protocol = json.loads(json.dumps({
        "split": "test", "examples_per_model": len(dataset), "config": config.to_dict(),
        "models": MODELS, "prompt": PROMPT, "reasoning_cap": REASONING_CAP,
        "completion_cap": COMPLETION_CAP, "request_order_seed": 42,
        "metric": "Mean Euclidean XY error at +3 s in native pixels",
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
    }))
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        protocol_path = root / "protocol.json"
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
            raise RuntimeError("Run protocol differs. Choose a new output directory.")
        if not protocol_path.exists():
            write_json(protocol_path, protocol)
        if args.prepare_only:
            clips = root / "clips"
            clips.mkdir(exist_ok=True)
            print(prepare_clip(clips, dataset, 102))
            return
        key = next(line.split("=", 1)[1].strip() for line in reversed(Path(".env").read_text().splitlines())
                   if line.startswith("OPENROUTER_API_KEY="))
        print("Started", datetime.now(timezone.utc).isoformat(), flush=True)
        run(root, dataset, key)


if __name__ == "__main__":
    main()
