import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from .common import EXAMPLES, NAMES, put
from .inference import Predictor


def parity(run,pred):
    for name in NAMES:
        expected = json.loads((run/"checkpoints"/name/"export.json").read_text())["probabilities"]
        actual = [pred.predict(t)["scores"][name] for t in EXAMPLES]
        np.testing.assert_allclose(actual,expected,rtol=0,atol=1e-5)


def evaluate(run):
    import re
    pred = Predictor(run)
    reports = run/"reports"
    path = reports/"metrics.json"
    if path.exists():
        return json.loads(path.read_text())
    manifest = json.loads((run/"manifest.json").read_text())
    title = f"{run.parent.name} · {run.name} · train/val/test " + "/".join(str(sum(manifest["counts"][k])) for k in ("train","validation","test"))
    fig, axes = plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
    cmfig, cm_axes = plt.subplots(2,3,figsize=(11,6),constrained_layout=True)
    fig.suptitle(title)
    cmfig.suptitle(title)
    metrics, votes = {}, {}
    with np.load(run/"features.npz") as data:
        x,y = data["x_test"],data["y_test"]
    for j,name in enumerate(NAMES):
        score = pred.models[name].predict(x,batch_size=64,verbose=0).ravel()
        votes[name] = vote = (score >= .5).astype(int)
        cm = confusion_matrix(y,vote,labels=[0,1])
        norm = cm/cm.sum(axis=1,keepdims=True)
        hist = pd.read_csv(run/"histories"/f"{name}.csv")
        metrics[name] = dict(accuracy=accuracy_score(y,vote),precision=precision_score(y,vote,zero_division=0),
            recall=recall_score(y,vote,zero_division=0),f1=f1_score(y,vote,zero_division=0),
            macro_f1=f1_score(y,vote,average="macro"),support=cm.sum(axis=1).tolist(),counts=cm.tolist(),
            normalized=norm.tolist(),seconds=hist.seconds.sum(),peak_mib=hist.peak_mib.max(),
            parameters=pred.models[name].count_params(),best_epoch=int(hist.loc[hist.val_loss.idxmin(),"epoch"]))
        for ax,key in zip(axes[:,j],["accuracy","loss"]):
            ax.plot(hist.epoch,hist[key],label="Train")
            ax.plot(hist.epoch,hist["val_"+key],label="Validation")
            ax.set(xlabel="Epoch",ylabel=key,title=name.upper())
            ax.legend()
        for ax,m,label in zip(cm_axes[:,j],[cm,norm],["Count","Row fraction"]):
            ax.imshow(m,cmap="Blues")
            for (r,c),v in np.ndenumerate(m):
                ax.text(c,r,f"{v:.2f}" if label=="Row fraction" else str(v),ha="center",
                        color="white" if v>m.max()*.65 else "black")
            ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Negative","Positive"],yticklabels=["Negative","Positive"],
                   xlabel="Predicted",ylabel="Actual",title=f"{name.upper()} · {label}")
    fig.savefig(reports/"curves.png",dpi=150)
    cmfig.savefig(reports/"confusion.png",dpi=150)
    plt.close("all")
    disagreements = pd.DataFrame(votes)
    texts = pd.read_csv(run/"test_text.csv",keep_default_na=False).clean
    differing = disagreements.nunique(axis=1)>1
    disagreements["actual"] = y
    disagreements["negation"] = texts.str.contains(r"\b(?:never|no|not)\b")
    cases = disagreements[differing].sort_values("negation",ascending=False,kind="stable").head(5).copy()
    local = cases.copy()
    local["clean"] = texts.loc[cases.index]
    local.to_csv(run/"disagreements-private.csv",index_label="test_row")
    cases.to_csv(reports/"disagreements.csv",index_label="test_row")
    put(path,metrics)
    return metrics


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("action",choices=["parity","evaluate"])
    args=p.parse_args()
    if args.action=="parity":
        parity(args.run,Predictor(args.run))
    else:
        print(json.dumps(evaluate(args.run),indent=2))
