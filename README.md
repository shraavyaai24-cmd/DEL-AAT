# Automated Essay Scoring with Fairness Analysis

## Status
| Part | State |
|---|---|
| Data preparation, CPU baselines, fairness metrics | Run; outputs are in `results/` |
| BiLSTM, DistilBERT, DeBERTa-v3-small (`src/train.py`) | Code written, **not yet run or tested** |
| Dashboard (`app.py`) | Written, not yet launched |

## Run on Windows
    python -m venv .venv
    .venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

## Reproduce the baselines
Get the PERSUADE 2.0 train CSV (https://github.com/scrosseye/persuade_corpus_2.0), then:

    python src/prepare_data.py persuade_corpus_2.0_train.csv
    python src/baseline.py

The data is not included in this project. Check its licence before sharing it.

## Neural models (Colab T4)
    pip install -r requirements-train.txt
    python src/train.py --model bilstm
    python src/train.py --model distilbert-base-uncased
    python src/train.py --model microsoft/deberta-v3-small
    python src/train.py --model microsoft/deberta-v3-small --reweight

## Deploy on Render
New Web Service, connect the GitHub repo, then:
- Build command: `pip install -r requirements.txt`
- Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0`
https://drive.google.com/file/d/1otetCCdA3v8M3_b6S3A5O0H4dTUEHafI/view?usp=sharing
