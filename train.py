"""Neural models (needs a GPU, e.g. Colab T4).
  python src/train.py --model bilstm
  python src/train.py --model distilbert-base-uncased
  python src/train.py --model microsoft/deberta-v3-small [--reweight]
  Distilled student: --model distilbert-base-uncased --teacher results/<run>_seed{seed}_train.npy
"""
import argparse, json, re, random, time, collections
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="microsoft/deberta-v3-small")
ap.add_argument("--reweight", action="store_true")
ap.add_argument("--teacher")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--bs", type=int, default=8)
ap.add_argument("--accum", type=int, default=2)
ap.add_argument("--lr", type=float)
a = ap.parse_args()
dev_ = "cuda" if torch.cuda.is_available() else "cpu"
lstm = a.model == "bilstm"
lr = a.lr or (1e-3 if lstm else 2e-5)
name = a.model.split("/")[-1] + ("_rw" if a.reweight else "") + ("_kd" if a.teacher else "")
words = lambda t: re.findall(r"[a-z']+", t.lower())

class BiLSTM(nn.Module):
    def __init__(s, n):
        super().__init__()
        s.emb = nn.Embedding(n, 128, padding_idx=0)
        s.rnn = nn.LSTM(128, 128, batch_first=True, bidirectional=True)
        s.head = nn.Linear(256, 1)
    def forward(s, input_ids, attention_mask):
        h = s.rnn(s.emb(input_ids))[0]
        m = attention_mask[..., None]
        return s.head((h * m).sum(1) / m.sum(1))

all_runs = []
for seed in SEEDS:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    tr, dv, te = split(load(), seed)
    if lstm:
        cnt = collections.Counter(w for t in tr.full_text for w in words(t))
        vocab = {w: i + 2 for i, (w, _) in enumerate(cnt.most_common(30000))}
        def encode(texts):
            ids = [[vocab.get(w, 1) for w in words(t)][:700] or [1] for t in texts]
            n = max(map(len, ids))
            return dict(input_ids=torch.tensor([x + [0] * (n - len(x)) for x in ids]),
                        attention_mask=torch.tensor([[1.] * len(x) + [0.] * (n - len(x)) for x in ids]))
        net = BiLSTM(len(vocab) + 2)
    else:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        tok = AutoTokenizer.from_pretrained(a.model)
        encode = lambda texts: dict(tok(list(texts), truncation=True, max_length=512, padding=True, return_tensors="pt"))
        net = AutoModelForSequenceClassification.from_pretrained(a.model, num_labels=1).float()
    net.to(dev_)
    target = tr.holistic_essay_score.to_numpy(np.float32)
    if a.teacher:
        target = (0.5 * target + 0.5 * np.load(a.teacher.format(seed=seed))).astype(np.float32)
    weight = np.ones(len(tr), np.float32)
    if a.reweight:  # balance the (score, ELL status) cells
        key = tr.holistic_essay_score.astype(str) + "_" + tr.ell_status.fillna("").astype(str)
        weight = (1 / np.sqrt(key.map(key.value_counts()).to_numpy())).astype(np.float32)
        weight /= weight.mean()
    scale = lambda s: (s - 1) / 5  # model predicts in [0, 1]
    collate = lambda b: (encode([x[0] for x in b]), torch.tensor([x[1] for x in b]), torch.tensor([x[2] for x in b]))
    loader = DataLoader(list(zip(tr.full_text, scale(target), weight)), a.bs, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * (len(loader) // a.accum + 1))
    scaler = torch.amp.GradScaler(enabled=dev_ == "cuda")

    def forward(x):
        out = net(**{k: v.to(dev_) for k, v in x.items()})
        return (out if lstm else out.logits).squeeze(-1)

    @torch.no_grad()
    def predict(texts):
        net.eval(); texts = list(texts)
        p = [forward(encode(texts[i:i + 16])).float().cpu() for i in range(0, len(texts), 16)]
        return torch.cat(p).numpy() * 5 + 1

    best, t0 = -1, time.time()
    for epoch in range(a.epochs):
        net.train(); opt.zero_grad()
        for i, (x, y, w) in enumerate(loader):
            with torch.autocast(dev_, dtype=torch.float16, enabled=dev_ == "cuda"):
                loss = (w.to(dev_) * (forward(x) - y.to(dev_)) ** 2).mean() / a.accum
            scaler.scale(loss).backward()
            if (i + 1) % a.accum == 0 or i + 1 == len(loader):
                scaler.step(opt); scaler.update(); opt.zero_grad(); sch.step()
        dp = predict(dv.full_text); q = qwk(dv.holistic_essay_score, dp)
        print(f"seed {seed} epoch {epoch + 1}: dev QWK {q:.4f}")
        if q > best:
            best, dev_pred, test_pred, train_pred = q, dp, predict(te.full_text), predict(tr.full_text)
    np.save(f"results/{name}_seed{seed}_train.npy", train_pred)
    aligned = score_align(test_pred, dv.holistic_essay_score.to_numpy(), dev_pred)
    for label, p in [(name, test_pred), (name + "_aligned", aligned)]:
        f, g = fairness(te, p)
        f.to_csv(f"results/{label}_seed{seed}_fairness.csv", index=False)
        g.to_csv(f"results/{label}_seed{seed}_groups.csv", index=False)
        te[["essay_id_comp", "holistic_essay_score"]].assign(pred=p).to_csv(f"results/{label}_seed{seed}_preds.csv", index=False)
        all_runs.append(dict(model=label, seed=seed, **evaluate(te, p), minutes=(time.time() - t0) / 60,
                             params=sum(q.numel() for q in net.parameters()),
                             gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if dev_ == "cuda" else 0))
    pd.DataFrame(all_runs).to_csv(f"results/{name}_runs.csv", index=False)
    json.dump(vars(a) | {"lr": lr}, open(f"results/{name}_config.json", "w"))
