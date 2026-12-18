"""Report paired fixed Qwen outcomes, preserving any unavailable candidate arm."""
import argparse
import json
from pathlib import Path
import numpy as np
from cv_final_project.bottle_holdout_score import CLASSES, digest, confusion_draws, score_arms
from cv_final_project.bottle_paper_metrics import SceneSummary, measure
from cv_final_project.bottle_paper_receipt import read_receipt, write_once

EXPECTED = ("0.8B-video","2B-video","4B-video","9B-video","27B-video","4B-image")
p=argparse.ArgumentParser(description=__doc__)
p.add_argument("output",type=Path)
p.add_argument("supervised",type=Path)
p.add_argument("stage",type=Path)
p.add_argument("audit",type=Path)
p.add_argument("ledger",nargs="+",help="arm=absolute audited ledger path")
a=p.parse_args()
inputs={name:Path(path) for name,path in (entry.split("=",1) for entry in a.ledger)}
assert set(inputs).issubset(EXPECTED)
supervised_final=read_receipt(a.supervised/"final.json")
assert digest(a.supervised/"rows.npz")==supervised_final["rows.npz"]
audit=json.loads(a.audit.read_text())
roster=json.loads((a.stage/"roster.json").read_text())
assert audit["roster_sha256"]==digest(a.stage/"roster.json")
assert set(audit["arms"])==set(inputs)
with np.load(a.supervised/"rows.npz") as rows:
    matched=rows["matched"]
    y,scene=rows["target"][matched],rows["scene"][matched]
    draws=SceneSummary(rows["scene_ids"])
    np.testing.assert_array_equal(draws.weights,rows["scene_weights"])
    arms={name: rows[name].argmax(2) for name in ("oracle","spatial_direct","spatial_forecast")}
    arms.update({name: rows[name].argmax(2)[:,matched] for name in ("current","forecast")})
    arms["majority"]=np.zeros((1,len(y)),dtype=int)
    arms["clock"]=rows["clock_decisions"][None,matched]

completed={}
for name,path in inputs.items():
    assert digest(path)==audit["arms"][name]["responses_sha256"]
    ledger=[json.loads(line) for line in path.read_text().splitlines()]
    decisions=[]
    for response,expected in zip(ledger,roster,strict=True):
        assert all(response[k]==expected[k] for k in ("scene","attempt","end","target"))
        value=response["prediction"]
        decisions.append(3 if value is None else CLASSES.index(value))
    completed[name]=np.asarray([decisions])
    arms[name]=completed[name]

scores={}
for name, decisions in arms.items():
    scores[name]=np.stack([confusion_draws(draws,y,pred,scene)[1][:,0] for pred in decisions]).mean(0)
contrasts={f"{name}_minus_{other}":measure(scores[name]-scores[other]) for name in completed
           for other in arms if other not in completed}
summary=score_arms(draws,y,scene,completed)
write_once(a.output,dict(roster_sha256=audit["roster_sha256"],audit_sha256=digest(a.audit),
                        supervised_sha256=digest(a.supervised/"final.json"),
                        completed_arms=sorted(completed), unavailable_arms=sorted(set(EXPECTED)-set(inputs)),
                        scope="Reporting-only comparison of audited fixed assessment outputs",
                        observed_qwen=summary, secondary_qwen_vs_supervised=contrasts))
