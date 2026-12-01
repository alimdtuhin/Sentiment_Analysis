import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .common import NAMES
from .inference import Predictor
from .report import parity


def verify(run, notebook=True):
    manifest = json.loads((run/"manifest.json").read_text())
    result = json.loads((run/"reports/metrics.json").read_text())
    for name in NAMES:
        hist = pd.read_csv(run/"histories"/f"{name}.csv")
        assert hist.epoch.tolist()==list(range(1,11)) and np.isfinite(hist.to_numpy()).all(), name
        state = json.loads((run/"checkpoints"/name/"latest.json").read_text())
        assert state["fingerprint"]==manifest["fingerprint"] and len(state["history"])==10
        assert state["best_epoch"]==hist.val_loss.argmin()+1
        for epoch in (10,state["best_epoch"]):
            assert (run/"checkpoints"/name/f"epoch-{epoch}.keras").is_file()
        for v in result[name].values():
            assert np.isfinite(np.asarray(v)).all(), name
    parity(run,Predictor(run))
    if notebook:
        cells = json.loads((run/"reports/experiment.executed.ipynb").read_text())["cells"]
        for cell in cells:
            if cell["cell_type"]=="code" and "".join(cell["source"]).strip():
                assert cell["execution_count"] is not None
                assert all(o["output_type"]!="error" for o in cell["outputs"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--run",type=Path,required=True)
    verify(p.parse_args().run)
    print("Artifacts, histories, export parity and notebook cells verified.")
