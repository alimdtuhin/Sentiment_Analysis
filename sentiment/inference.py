import argparse
import json
import pickle
from pathlib import Path

from .common import NAMES, clean, encode, environment


class Predictor:
    def __init__(self,run):
        self.models = {}
        for name in NAMES:
            path = run/"models"/f"{name}_model.h5"
            if not path.exists():
                raise FileNotFoundError(f"Missing {name.upper()} model at {path}. Run python -m sentiment.train '{run}' {name} after notebook data preparation.")
            self.models[name] = environment().keras.models.load_model(path,compile=False)
        self.tok = pickle.loads((run/"tokenizer.pkl").read_bytes())

    def predict(self,text):
        cleaned = clean(text)
        if not cleaned:
            raise ValueError("Enter a tweet with words remaining after cleaning.")
        x = encode(self.tok,[text])
        return dict(cleaned=cleaned,unknown=bool((x[x!=0]==1).all()),truncated=len(cleaned.split())>50,
                    scores={name:float(model(x,training=False).numpy()[0,0]) for name,model in self.models.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("text")
    a = p.parse_args()
    print(json.dumps(Predictor(a.run).predict(a.text)))
