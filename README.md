# Sentiment Analysis

A reconstruction of the Sentiment140 recurrent-network comparison. Each model predicts a positive-class probability from an English tweet. The Mac profile samples up to 20,000 training, 2,500 validation and 2,500 test examples from the same fixed historical partitions as the full profile.

## Reproduce on a Mac

Use Python 3.11, approximately 4 GiB of available disk space for the subset workflow, and the pinned packages. The original archives are 81,363,704 and 862,182,613 bytes. The downloader reads only the compressed 100d GloVe member (134,300,389 bytes), checks its ZIP CRC and stores its plain text. Check space before fetching inputs.

```bash
df -h .
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/fetch_inputs.py tweets
python scripts/fetch_inputs.py glove
export SENTIMENT_PROFILE=mac SENTIMENT_RUN_ID=course-rebuild-01
bash scripts/run_mac.sh
streamlit run app.py -- --run "runs/$SENTIMENT_PROFILE/$SENTIMENT_RUN_ID"
```

On this machine the Python 3.11 executable is /opt/anaconda3/envs/ML-2026/bin/python. Existing local files can be supplied through SENTIMENT_DATA (Latin-1 CSV or original ZIP) and GLOVE_DATA (100d text or original ZIP). The script installs the named kernel under the project environment, tests recovery/serialization and executes the notebook with that kernel. Install Chromium with `python -m playwright install chromium` on machines without the standard Mac Chrome installation.

## Experiment

The inputs are the [Sentiment140 authors’ archive](https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip) and [Stanford GloVe 6B](https://nlp.stanford.edu/projects/glove/). The [dataset card](https://huggingface.co/datasets/stanfordnlp/sentiment140) describes distant supervision from emoticons. We validate 1.6 million training rows and their labels, remove empty texts, quarantine label conflicts by ID or cleaned text, and remove repeats. Split manifests, original row indices, actual hashes, and exclusion counts stay in the local run directory. The seeded stratified split measures generalization to new texts. A user can occur in several partitions.

A training-only vocabulary retains up to 19,999 token indices plus padding. Sequences are post-padded and post-truncated to 50. Each matched embedding starts with GloVe 100d and 28 zeros. Unmatched embeddings use a seeded uniform initialization in [-0.05, 0.05]. Index zero is masked. The trainable embedding is followed by 128 SimpleRNN, LSTM or GRU units and one sigmoid output. Each independent process starts with the same embeddings, seed and epoch permutations. Training uses Adam at 0.001, binary cross-entropy, batches of 64 and ten epochs.

The earliest validation-loss minimum selects each full model. Row-normalized confusion matrices condition on the actual class. Training time sums fit calls, including validation. Peak memory is the process high-water resident set from getrusage, converted to MiB. Separate model processes use the same hardware. Cost includes framework overhead.

## Recovery, verification and demo

Rerun the same script with the same inputs and run ID. Each atomic latest.json points to the last committed Keras training archive and the earliest best epoch. A death during checkpoint writing leaves the previous committed state available. Complete runs reuse their frozen exports and held-out report. Choose a new run ID for changed inputs, code or settings.

```bash
run="runs/mac/course-rebuild-01"
python -m sentiment.verify --run "$run"
python -m sentiment.inference --run "$run" "The train arrived early today"
python -m sentiment.bundle --run "$run"
python -m scripts.check_demo --run "$run"
unzip "$run/inference.zip" -d /tmp/sentiment-demo
streamlit run app.py -- --run /tmp/sentiment-demo
```

Only load trusted bundles. The portable ZIP includes the HDF5 exports, tokenizer, preprocessing rules, run configuration, manifest, aggregate figures and SHA-256 checksums. The browser check extracts the bundle, checks its hashes, compares UI scores with CLI output and captures the working app. Keep checkpoint-backup.zip alongside a backup of the original inputs to regenerate features and resume. The cleaned test excerpts used for disagreement inspection are local only.

## Full corpus on Colab

Mount persistent Drive storage before training. Use a Python 3.11 runtime with the pinned environment, clone the repository, and run the same shell script with these environment variables. Point the two input variables at the downloaded CSV/ZIP and 100d text/ZIP. Provision RAM and disk for the complete corpus. For browser testing install Playwright Chromium and its system dependencies.

```bash
export SENTIMENT_PROFILE=full SENTIMENT_RUN_ID=course-full-01
export SENTIMENT_RUNS=/content/drive/MyDrive/sentiment/runs
export SENTIMENT_DATA=/content/drive/MyDrive/sentiment/trainingandtestdata.zip
export GLOVE_DATA=/content/drive/MyDrive/sentiment/glove.6B.100d.txt
bash scripts/run_mac.sh
```

## Interpretation

Emoticons provide noisy polarity labels. Cleaning can remove meaningful hashtags, emoticons and punctuation. Mixed, neutral and sarcastic tweets still receive a binary decision at 0.5. Inspect the five selected disagreements in the local run, especially negation and implied sentiment. Student interpretation: relate one measured disagreement and the accuracy/cost tradeoff to the course material.

### Five held-out disagreements

The local disagreement file contains the cleaned examples. The following summaries preserve their test-row indices. Positive and negative refer to the dataset labels.

| Row | Context | Model decisions |
|---:|---|---|
| 18 | A reluctant runner expresses interest in joining next time. | LSTM and GRU recovered the positive label. SimpleRNN predicted negative. |
| 97 | An approving remark is followed by disappointment about distance. | SimpleRNN matched the negative label. Both gated models predicted positive. |
| 185 | The writer asks whether someone else is posting for a friend and expresses concern. | SimpleRNN matched the negative label. LSTM and GRU predicted positive. |
| 195 | The writer is ill and regrets missing an enjoyable outing. | LSTM and GRU matched the negative label. SimpleRNN predicted positive. |
| 228 | A remark about working without a break ends in approval. | LSTM and GRU matched the positive label. SimpleRNN predicted negative. |

All five contain negation. Its scope matters: a negative description can appear within a favorable overall judgment. The texts alone provide insufficient evidence to classify any of these five as sarcastic.

## Measured comparison

mac profile, run `course-rebuild-01`. train 20,000, validation 2,500, test 2,500.

| Model | Best epoch | Accuracy | Precision (+) | Recall (+) | F1 (+) | Macro-F1 | Fit seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| RNN | 1 | 0.7468 | 0.7895 | 0.6680 | 0.7237 | 0.7450 | 98.7 | 583.4 |
| LSTM | 1 | 0.7672 | 0.7525 | 0.7913 | 0.7714 | 0.7671 | 203.2 | 543.9 |
| GRU | 1 | 0.7716 | 0.7671 | 0.7752 | 0.7711 | 0.7716 | 170.6 | 641.5 |

![Streamlit demo](results/mac/course-rebuild-01/demo.png)
