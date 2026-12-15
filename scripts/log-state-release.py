"""Log aggregate results after independent verification. No data artifacts are uploaded."""

import argparse, hashlib, json
from pathlib import Path
import wandb

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("plan", type=Path)
p.add_argument("report", type=Path)
a = p.parse_args()
plan = json.loads(a.plan.read_text())
result = json.loads(a.report.read_text())
if hashlib.sha256(a.plan.read_bytes()).hexdigest() != result["seal"]:
    raise ValueError("seal mismatch")
config = {k: v for k, v in plan.items() if k != "controls"}
config["seal"] = result["seal"]
config["report_sha256"] = hashlib.sha256(a.report.read_bytes()).hexdigest()
with wandb.init(
    entity="cv-final-project",
    project="libero-forecasting",
    name="eval-ridge-moderate-frozen-seed2026-" + result["seal"][:8],
    config=config,
) as run:
    for method, values in result["metrics"].items():
        run.log({method + "/" + k: v for k, v in values.items() if v is not None})
    run.summary["contrasts_cm"] = result["contrasts"]
    print(run.url)
