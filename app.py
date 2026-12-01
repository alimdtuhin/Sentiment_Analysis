import argparse
import json
from pathlib import Path

import pandas as pd
import streamlit as st
import altair as alt

from sentiment.common import EXAMPLES, NAMES
from sentiment.inference import Predictor

parser = argparse.ArgumentParser()
parser.add_argument("--run",type=Path,default=Path("runs/mac/course-rebuild-01"))
run = parser.parse_args().run.resolve()
st.set_page_config(page_title="Sentiment Analysis",layout="centered")
st.title("Sentiment Analysis")
demo, results = st.tabs(["Analyze a tweet","Experiment results"])


@st.cache_resource
def load(path, fingerprint):
    return Predictor(path)


def choose(text):
    st.session_state.tweet = text
    st.session_state.pop("analysis",None)


with demo:
    text = st.text_area("Tweet",value=EXAMPLES[0],key="tweet")
    for i,column in enumerate(st.columns(3)):
        column.button(["Picnic","Holiday","Broken lift"][i],on_click=choose,args=(EXAMPLES[i],))
    if st.button("Analyze sentiment",type="primary"):
        st.session_state.pop("analysis",None)
        try:
            fingerprint = (run/"manifest.json").read_text() if (run/"manifest.json").exists() else ""
            st.session_state.analysis = text,load(run,fingerprint).predict(text)
        except (ValueError,FileNotFoundError) as exc:
            st.warning(str(exc))
    if "analysis" in st.session_state:
        original, result = st.session_state.analysis
        model = st.selectbox("Selected model",NAMES,format_func=str.upper)
        scores = result["scores"]
        value = scores[model]
        st.metric(f"{model.upper()} · {'Positive' if value>=.5 else 'Negative'}",f"{value:.4f}")
        st.caption("Positive-class probability · model estimate")
        data = pd.DataFrame({"Model":[n.upper() for n in NAMES],"Score":scores.values()})
        bars = alt.Chart(data).mark_bar().encode(x=alt.X("Score:Q",scale=alt.Scale(domain=[0,1])),
            y=alt.Y("Model:N",sort=list(data.Model)),color=alt.condition("datum.Score >= 0.5",alt.value("#187855"),alt.value("#b44a37")),
            tooltip=["Model",alt.Tooltip("Score",format=".5f")])
        cutoff = alt.Chart(pd.DataFrame({"cut":[.5]})).mark_rule(strokeDash=[4,3]).encode(x="cut:Q")
        st.altair_chart((bars+cutoff).properties(height=110),use_container_width=True)
        if min(scores.values()) < .5 <= max(scores.values()):
            st.info("The models disagree on the sentiment at the 0.5 cutoff.")
        if result["unknown"]:
            st.warning("All tokens are unknown to the training vocabulary.")
        if result["truncated"]:
            st.warning("Only the first 50 tokens were scored.")
        left,right = st.columns(2)
        left.markdown("**Original text**")
        left.text(original)
        right.markdown("**Cleaned text**")
        right.text(result["cleaned"])

with results:
    if (run/"manifest.json").exists():
        manifest = json.loads((run/"manifest.json").read_text())
        st.caption(f"{manifest['settings']['profile']} · {manifest['run_id']} · " +
                   " / ".join(f"{k} {sum(v):,}" for k,v in manifest["counts"].items()))
    path = run/"reports/metrics.json"
    if path.exists():
        metrics = pd.DataFrame(json.loads(path.read_text())).T
        st.dataframe(metrics[["accuracy","precision","recall","f1","macro_f1","seconds","peak_mib"]].astype(float))
        for name in ["curves","confusion"]:
            st.image(str(run/"reports"/f"{name}.png"))
    else:
        st.info("Held-out evaluation is pending for this run.")
