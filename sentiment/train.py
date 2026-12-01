import argparse
import csv
import fcntl
import json
import os
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np

from .common import EXAMPLES, NAMES, encode, environment, put, sha


def build(name, matrix, cfg):
    tf = environment()
    k = tf.keras
    recurrent = dict(rnn=k.layers.SimpleRNN, lstm=k.layers.LSTM, gru=k.layers.GRU)[name]
    model = k.Sequential([k.Input((cfg["length"],), dtype="int32"),
                          k.layers.Embedding(*matrix.shape, mask_zero=True, weights=[matrix]),
                          recurrent(cfg["units"]), k.layers.Dense(1,activation="sigmoid")])
    model.compile(k.optimizers.Adam(cfg["learning_rate"]), "binary_crossentropy", metrics=["accuracy"])
    return model


def fit(run, name, stop=None):
    ck = run/"checkpoints"/name
    ck.mkdir(parents=True, exist_ok=True)
    with (ck/"lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _fit(run,name,stop,ck)


def _fit(run,name,stop,ck):
    tf = environment()
    manifest = json.loads((run/"manifest.json").read_text())
    for filename,digest in manifest.get("prepared_sha256",{}).items():
        if sha(run/filename) != digest:
            raise ValueError(f"Prepared input changed: {filename}")
    cfg = manifest["settings"]
    snapshot = ck/"latest.json"
    state = dict(fingerprint=manifest["fingerprint"],history=[],best_epoch=0,best_loss=None)
    if snapshot.exists():
        state = json.loads(snapshot.read_text())
        if state["fingerprint"] != manifest["fingerprint"]:
            raise ValueError("Checkpoint fingerprint mismatch")
    rows = state["history"]
    start = len(rows)
    with np.load(run/"features.npz") as data:
        if start < cfg["epochs"]:
            model = (tf.keras.models.load_model(ck/f"epoch-{start}.keras") if start
                     else build(name,data["embedding"],cfg))
            x,y = data["x_train"], data["y_train"]
            validation = data["x_validation"], data["y_validation"]
        for epoch in range(start+1,cfg["epochs"]+1):
            indices = np.random.default_rng(42+epoch).permutation(len(x))
            begin = time.monotonic()
            hist = model.fit(x[indices],y[indices], validation_data=validation, batch_size=cfg["batch"],
                             epochs=1,shuffle=False,verbose=0).history
            elapsed = time.monotonic()-begin
            row = {k:float(v[0]) for k,v in hist.items()}
            if not all(np.isfinite(v) for v in row.values()):
                raise ValueError("Nonfinite training metric")
            row.update(epoch=epoch, seconds=elapsed,
                       peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=="darwin" else 1024))
            model.save(ck/"pending.keras")
            (ck/"pending.keras").replace(ck/f"epoch-{epoch}.keras")
            if state["best_loss"] is None or row["val_loss"] < state["best_loss"]:
                state.update(best_epoch=epoch,best_loss=row["val_loss"])
            rows.append(row)
            put(snapshot,state)
            for path in ck.glob("epoch-*.keras"):
                if int(path.stem.split("-")[1]) not in (epoch,state["best_epoch"]):
                    path.unlink()
            print(name,epoch,row,flush=True)
            if stop == epoch:
                return
    modeldir = run/"models"
    modeldir.mkdir(exist_ok=True)
    historydir = run/"histories"
    historydir.mkdir(exist_ok=True)
    with (historydir/f"{name}.csv").open("w") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    dest = modeldir/f"{name}_model.h5"
    if dest.exists() and (ck/"export.json").exists():
        return
    best = tf.keras.models.load_model(ck/f"epoch-{state['best_epoch']}.keras")
    tok = pickle.loads((run/"tokenizer.pkl").read_bytes())
    probs = best(encode(tok,EXAMPLES),training=False).numpy().ravel().tolist()
    best.save(modeldir/f"{name}.tmp.h5")
    (modeldir/f"{name}.tmp.h5").replace(dest)
    put(ck/"export.json",dict(probabilities=probs,parameters=best.count_params()))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("name",choices=NAMES)
    p.add_argument("--stop",type=int)
    args = p.parse_args()
    fit(args.run,args.name,args.stop)
