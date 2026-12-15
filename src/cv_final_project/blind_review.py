"""Portable review queue with separate, explicitly revealed comparison data."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import shutil
import zipfile

REVEAL = """
const reveal=el("reveal");
let exported=false;
function gate(){
  reveal.disabled=!exported||!rows.every(r=>reviews.get(r.id)?.decision);
}
el("export").addEventListener("click",()=>{exported=true;gate()});
reveal.onclick=()=>{
  gate();
  if(reveal.disabled||!confirm("Show both model timestamps? Keep your exported blind review unchanged."))return;
  const script=document.createElement("script");
  script.src="comparison.js";
  script.onerror=()=>{el("error").textContent="Missing comparison.js"};
  script.onload=()=>{
    const table=el("comparison");
    table.replaceChildren();
    const heading=table.insertRow();
    for(const title of ["Clip","Your decision","Original","Repeat"]){
      const th=document.createElement("th");th.textContent=title;heading.append(th);
    }
    for(const [i,r] of rows.entries()){
      const review=reviews.get(r.id),pair=window.comparison[r.id],tr=table.insertRow();
      const fmt=t=>t==null?"Unresolved":seconds(t);
      for(const text of [String(i+1),review.onset==null?decisions[review.decision]:fmt(review.onset),
                         fmt(pair[0]),fmt(pair[1])])tr.insertCell().textContent=text;
    }
    table.hidden=false;table.scrollIntoView();
  };
  document.body.append(script);
};
"""


def build(ledger, output):
    pairs = list(
        map(json.loads, (ledger / "repeat-only.jsonl").read_text().splitlines())
    )
    random.Random(437).shuffle(pairs)
    videos = output / "videos"
    videos.mkdir(parents=True, exist_ok=True)
    rows = []
    comparison = {}
    for i, pair in enumerate(pairs, 1):
        e = pair["episode_id"]
        rel = e.split("/", 1)[1]
        key = "moderate-" + rel.replace("/", "-")
        video = videos / f"{i:02d}.mp4"
        shutil.copyfile(ledger / "raw" / rel / "episode.mp4", video)
        if hashlib.sha256(video.read_bytes()).hexdigest() != pair["video_sha256"]:
            raise ValueError(video)
        rows.append(
            dict(
                id=key,
                episode_id=e,
                split="train",
                video_sha256=pair["video_sha256"],
                video=video.relative_to(output).as_posix(),
            )
        )
        comparison[key] = [pair["original"], pair["repeat"]]
    if len(comparison) != 40:
        raise ValueError("expected 40 distinct training examples")
    html = (
        Path(__file__).resolve().parents[2] / "scripts/task3-review.html"
    ).read_text()
    html = html.replace("Task 3 · Rollout review", "Task 3 · Blind timing review")
    html = html.replace(
        "</style>",
        """[hidden]{display:none!important}
    table{margin:24px auto;border-collapse:collapse}td,th{padding:8px 16px;border-bottom:1px solid #ccd}
    </style>""",
    )
    html = html.replace(
        "</header>",
        """</header>
    <p>The goal is to put the black bowl in the bottom drawer and close it.
    Watch the whole rollout before marking the earliest visible breakdown that leads to failure.
    Ignore temporary mistakes followed by recovery. If several times seem plausible, choose Ambiguous and leave a note.</p>
    <button id="reveal" disabled>Compare after reviewing and exporting all clips</button>
    <table id="comparison" hidden></table>""",
    )
    html = html.replace(
        '<div class="controls"><button id="before">', '<div hidden><button id="before">'
    )
    html = html.replace("<h3>Gemini prediction</h3>", "<div hidden>").replace(
        '<p id="evidence"></p>', '<p id="evidence"></p></div>'
    )
    html = html.replace('<button id="accept">', '<button hidden id="accept">')
    html = html.replace("<kbd>P</kbd>Predicted onset &nbsp; ", "").replace(
        'correct:"Corrected"', 'correct:"Marked"'
    )
    html = html.replace('r.split+" · "+r.id', '"Training rollout"').replace(
        'el("id").textContent=r.id', 'el("id").textContent="Clip "+(i+1)'
    )
    html = html.replace(
        "function save(change){",
        'function save(change){exported=false;reveal.disabled=true;el("comparison").hidden=true;',
    )
    html = html.replace("try{init()}", REVEAL + "\ntry{init()}")
    (output / "index.html").write_text(html)
    (output / "data.js").write_text("window.rows=" + json.dumps(rows) + ";")
    (output / "comparison.js").write_text(
        "window.comparison=" + json.dumps(comparison) + ";"
    )
    with zipfile.ZipFile(output.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        for path in [
            output / "index.html",
            output / "data.js",
            output / "comparison.js",
            *sorted(videos.glob("*.mp4")),
        ]:
            z.write(path, path.relative_to(output.parent))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ledger", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    build(args.ledger, args.output)
