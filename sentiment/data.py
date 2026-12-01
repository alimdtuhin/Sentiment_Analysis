import contextlib
import hashlib
import importlib.metadata
import json
import os
import pickle
import platform
import zipfile

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

from .common import ROOT, VERSION, clean, encode, environment, put, sha
from pathlib import Path

SPLITS = ("train", "validation", "test")
CSV = "training.1600000.processed.noemoticon.csv"


@contextlib.contextmanager
def member(path, name):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive, archive.open(name) as f:
            yield f
    else:
        with path.open("rb") as f:
            yield f


def inputs(run):
    cfg = yaml.safe_load((ROOT / "configs" / (run.parent.name + ".yaml")).read_text())
    paths = [Path(os.getenv(var, ROOT / "data" / default))
             for var, default in [("SENTIMENT_DATA", "sentiment140.zip"), ("GLOVE_DATA", "glove.6B.zip")]]
    return cfg, paths, {p.name: sha(p) for p in paths}


def partition(frame, limits):
    reasons = pd.Series("", index=frame.index)
    for key in ("id", "clean"):
        bad = frame.groupby(key, sort=False).label.transform("nunique").gt(1)
        reasons.loc[bad] = "conflicting_" + key
    reasons.loc[frame.clean.eq("")] = "empty"
    good = frame[reasons.eq("")]
    duplicate = good.id.duplicated() | good.clean.duplicated()
    reasons.loc[good.index[duplicate]] = "duplicate"
    good = good[~duplicate]
    train, rest = train_test_split(good, test_size=.2, stratify=good.label, random_state=42)
    val, test = train_test_split(rest, test_size=.5, stratify=rest.label, random_state=42)
    parts = []
    manifest = []
    for name, part, limit in zip(SPLITS, (train, val, test), limits):
        selected = part
        if limit and len(part) > limit:
            selected, _ = train_test_split(part, train_size=limit, stratify=part.label, random_state=42)
        records = part[["id", "label"]].copy()
        records["text_sha256"] = part.clean.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
        records["split"] = name
        records["selected"] = records.index.isin(selected.index)
        manifest.append(records)
        parts.append(selected)
    manifest = pd.concat(manifest)
    assert manifest.id.is_unique and manifest.text_sha256.is_unique
    return parts, manifest, reasons[reasons.ne("")]


def prepare_data(run, paths, cfg):
    with member(paths[0], CSV) as f:
        chunks = []
        for chunk in pd.read_csv(f, header=None, names=["label","id","date","query","user","text"],
                                 encoding="latin1", keep_default_na=False, chunksize=50000):
            if not chunk.label.isin([0, 4]).all():
                raise ValueError("Unexpected label")
            chunks.append(pd.DataFrame(dict(id=chunk.id, label=chunk.label // 4,
                                            clean=chunk.text.map(clean))))
    frame = pd.concat(chunks, ignore_index=True)
    if len(frame) != 1600000:
        raise ValueError(f"Expected 1600000 rows, found {len(frame)}")
    parts, manifest, excluded = partition(frame, cfg["limits"])
    manifest.to_csv(run / "partitions.csv.gz", index_label="source_row", compression={"method":"gzip","mtime":0})
    excluded.to_csv(run / "exclusions.csv.gz", index_label="source_row", header=["reason"])
    return parts, excluded.value_counts().to_dict()


def eda(parts):
    lengths = parts[0].clean.str.split().str.len()
    return dict(train_length_quantiles=lengths.quantile([0,.25,.5,.75,.95,1]).to_dict(),
                truncation_rates={k:float(p.clean.str.count(" ").ge(50).mean()) for k,p in zip(SPLITS,parts)},
                counts={k:p.label.value_counts().sort_index().tolist() for k,p in zip(SPLITS,parts)})


def prepare_features(run, cfg, paths, hashes, parts, stats, excluded):
    tf = environment()
    from tensorflow.keras.preprocessing.text import Tokenizer
    tok = Tokenizer(num_words=cfg["vocabulary"], oov_token="<UNK>", filters="")
    tok.fit_on_texts(parts[0].clean)
    vocab = {k:v for k,v in tok.word_index.items() if v < tok.num_words}
    matrix = np.random.default_rng(42).uniform(-.05,.05,(len(vocab)+1,128)).astype("float32")
    matrix[0] = 0
    hits = 0
    with member(paths[1], "glove.6B.100d.txt") as f:
        for line in f:
            word, values = line.split(b" ",1)
            index = vocab.get(word.decode())
            if index:
                matrix[index,:100] = np.asarray(values.split(), dtype="float32")
                matrix[index,100:] = 0
                hits += 1
    arrays = {"embedding":matrix}
    for key, part in zip(SPLITS,parts):
        arrays["x_"+key] = encode(tok, part.clean)
        arrays["y_"+key] = part.label.to_numpy(dtype="int32")
    config = dict(version=VERSION, vocabulary=vocab, length=50, padding="post", truncating="post",
                  labels={"0":"negative","1":"positive"}, unknown=1)
    fingerprint = hashlib.sha256(json.dumps([cfg,hashes,config,sha(run/"partitions.csv.gz"),
            sha(Path(__file__)),sha(ROOT/"sentiment/common.py"),sha(ROOT/"sentiment/train.py"),
            tf.__version__,importlib.metadata.version("keras")], sort_keys=True).encode()).hexdigest()
    path = run/"manifest.json"
    if path.exists() and json.loads(path.read_text())["fingerprint"] != fingerprint:
        raise ValueError("Run fingerprint changed. Choose a new run ID.")
    np.savez(run/"features.npz", **arrays)
    parts[2].clean.to_csv(run/"test_text.csv", index=False)
    (run/"tokenizer.pkl").write_bytes(pickle.dumps(tok))
    put(run/"preprocessing.json",config)
    put(path,dict(run_id=run.name,settings=cfg,input_sha256=hashes,fingerprint=fingerprint,
                  prepared_sha256={n:sha(run/n) for n in ["features.npz","tokenizer.pkl","partitions.csv.gz","preprocessing.json"]},
                  excluded=excluded,embedding_matches=hits,embedding_vocabulary=len(vocab),
                  versions={k:importlib.metadata.version(k) for k in ["tensorflow","keras","numpy","pandas","scikit-learn"]},
                  python=platform.python_version(), device=[d.name for d in tf.config.list_physical_devices()],
                  artifacts=["models","checkpoints","histories","reports","tokenizer.pkl","preprocessing.json"], **stats))
