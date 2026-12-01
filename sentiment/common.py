import hashlib
import html
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("rnn", "lstm", "gru")
VERSION = "1"
EXAMPLES = json.loads((ROOT / "examples/tweets.json").read_text())


def clean(text):
    text = html.unescape(text).lower()
    text = re.sub(r"(?:https?://|www\.)\S+|[@#]\w+", " ", text)
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", text).split())


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def put(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def encode(tok, texts):
    from tensorflow.keras.utils import pad_sequences
    return pad_sequences(tok.texts_to_sequences([clean(t) for t in texts]),
                         maxlen=50, padding="post", truncating="post")


def environment():
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    tf.keras.utils.set_random_seed(42)
    return tf
