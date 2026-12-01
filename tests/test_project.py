import json
import pickle
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from sentiment.common import EXAMPLES, NAMES, ROOT, clean, encode, environment, put
from sentiment.data import partition
from sentiment.inference import Predictor
from sentiment.report import parity
from sentiment.train import build


def test_cleaning():
    assert clean("I NEVER liked @robot #rain! https://example.org/a &amp; tea.") == "i never liked tea"


def test_split():
    frame = pd.DataFrame(dict(id=range(200),label=[0,1]*100,clean=[f"text {i}" for i in range(200)]))
    frame.loc[200] = [0,1,"conflict"]
    frame.loc[201] = [500,0,"text 1"]
    frame.loc[202] = [501,0,""]
    frame.loc[203] = [3,1,"text 3"]
    a,m,e=partition(frame,[80,10,10])
    b,n,_=partition(frame,[80,10,10])
    pd.testing.assert_frame_equal(m,n)
    assert m.id.is_unique and m.text_sha256.is_unique
    assert all(len(x)==k for x,k in zip(a,[80,10,10]))
    assert set(e.index)=={0,1,200,201,202,203}


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    from tensorflow.keras.preprocessing.text import Tokenizer
    tf = environment()
    root = tmp_path_factory.mktemp("runs")
    original = root/"control"
    original.mkdir()
    tok = Tokenizer(num_words=20,oov_token="<UNK>",filters="")
    tok.fit_on_texts(["good news","terrible day"])
    (original/"tokenizer.pkl").write_bytes(pickle.dumps(tok))
    assert pickle.loads(pickle.dumps(tok)).word_index==tok.word_index
    matrix=np.random.default_rng(42).normal(size=(len(tok.word_index)+1,128)).astype("float32")
    matrix[0]=0
    cfg=dict(length=50,units=4,epochs=2,batch=4,learning_rate=.001,profile="test")
    put(original/"manifest.json",dict(fingerprint="fixture",settings=cfg,run_id="test",counts={}))
    x=encode(tok,["good news","terrible day"]*4)
    y=np.array([1,0]*4)
    np.savez(original/"features.npz",embedding=matrix,x_train=x,y_train=y,x_validation=x,y_validation=y)
    resumed=root/"resumed"
    shutil.copytree(original,resumed)
    mask=build("rnn",matrix,cfg).layers[0].compute_mask(tf.constant([[1,0]])).numpy().tolist()
    assert mask==[[True,False]]
    def train(run,name,*args):
        subprocess.run([sys.executable,"-m","sentiment.train",str(run),name,*args],check=True)
    train(original,"rnn")
    # SIGKILL after the flushed epoch receipt exercises the on-disk transaction.
    proc=subprocess.Popen([sys.executable,"-m","sentiment.train",str(resumed),"rnn"],
                          stdout=subprocess.PIPE,text=True)
    try:
        for line in proc.stdout:
            if line.startswith("rnn 1 "):
                proc.kill()
                break
        assert proc.wait(timeout=30) < 0
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    state=json.loads((resumed/"checkpoints/rnn/latest.json").read_text())
    assert len(state["history"])==1 and (resumed/"checkpoints/rnn/epoch-1.keras").exists()
    for name in NAMES:
        train(resumed,name)
    return original,resumed


def test_recovery(runs):
    control,resumed=runs
    states=[json.loads((r/"checkpoints/rnn/latest.json").read_text()) for r in runs]
    assert states[0]["best_epoch"]==states[1]["best_epoch"]
    for key in ("loss","accuracy","val_loss","val_accuracy","epoch"):
        np.testing.assert_allclose(*[[row[key] for row in s["history"]] for s in states],rtol=0,atol=1e-6)
    models=[environment().keras.models.load_model(r/"checkpoints/rnn/epoch-2.keras") for r in runs]
    for a,b in zip(models[0].weights+models[0].optimizer.variables,models[1].weights+models[1].optimizer.variables):
        np.testing.assert_allclose(a.numpy(),b.numpy(),rtol=0,atol=1e-6)


def test_export(runs):
    run=runs[1]
    parity(run,Predictor(run))


def test_ui_and_cli(runs,monkeypatch):
    run=runs[1]
    monkeypatch.setattr(sys,"argv",["app.py","--run",str(run)])
    at=AppTest.from_file(str(ROOT/"app.py")).run(timeout=90)
    at.button[3].click().run(timeout=90)
    cli=json.loads(subprocess.check_output([sys.executable,"-m","sentiment.inference","--run",str(run),EXAMPLES[0]],text=True))
    assert at.session_state["analysis"][1]["scores"]==cli["scores"]
    assert at.metric[0].value==f"{cli['scores']['rnn']:.4f}" and not at.exception
    at.text_area[0].input(" #gone @name").run()
    at.button[3].click().run()
    assert "remaining after cleaning" in at.warning[0].value
