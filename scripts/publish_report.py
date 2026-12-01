"""Refresh the tracked, aggregate course report after a verified local run."""
import argparse
import json
import shutil
from pathlib import Path

import nbformat
import pandas as pd

from sentiment.common import ROOT, NAMES
from sentiment.verify import verify


def publish(run):
    verify(run)
    reports=run/"reports"
    dest=ROOT/"results"/run.parent.name/run.name
    dest.mkdir(parents=True,exist_ok=True)
    for name in ["curves.png","confusion.png","demo.png","metrics.json","disagreements.csv"]:
        shutil.copy2(reports/name,dest/name)
    notebook=nbformat.read(reports/"experiment.executed.ipynb",as_version=4)
    for cell in notebook.cells:
        for output in cell.get("outputs",[]):
            if output.output_type=="stream":
                output.text=output.text.replace(str(ROOT),".").replace(str(Path.home()),"~")
    nbformat.write(notebook,dest/"experiment.executed.ipynb")
    manifest=json.loads((run/"manifest.json").read_text())
    metrics=json.loads((reports/"metrics.json").read_text())
    rows=["| Model | Best epoch | Accuracy | Precision (+) | Recall (+) | F1 (+) | Macro-F1 | Fit seconds | Peak MiB |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in NAMES:
        v=metrics[name]
        rows.append(f"| {name.upper()} | {v['best_epoch']} | {v['accuracy']:.4f} | {v['precision']:.4f} | {v['recall']:.4f} | {v['f1']:.4f} | {v['macro_f1']:.4f} | {v['seconds']:.1f} | {v['peak_mib']:.1f} |")
    rel=dest.relative_to(ROOT)
    counts=", ".join(f"{split} {sum(count):,}" for split,count in manifest["counts"].items())
    section=f"## Measured comparison\n\n{run.parent.name} profile, run `{run.name}`. {counts}.\n\n"+"\n".join(rows)
    section+=f"\n\n![Streamlit demo]({rel}/demo.png)\n"
    doc=ROOT/"README.md"
    doc.write_text(doc.read_text().split("## Measured comparison")[0].rstrip()+"\n\n"+section)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    publish(p.parse_args().run.resolve())
