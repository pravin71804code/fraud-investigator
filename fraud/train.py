"""Train and compare the models on identical splits.

Run:  python -m fraud.train               (the synthetic payments in PostgreSQL)
      python -m fraud.train --real        (public ULB credit card dataset, downloaded once)
"""
import json
import pickle
import sys
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import psycopg
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import StandardScaler

from fraud.config import ARTIFACTS, DB_ADMIN_URL, RESULTS
from fraud.data import START
from fraud.features import FEATURES, linked_payments, point_in_time, to_matrix
from fraud.models import MLP, GraphSAGE, predict, train

SEEDS = range(10)
REAL_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def load_synthetic():
    with psycopg.connect(DB_ADMIN_URL) as conn:
        def table(sql):
            cur = conn.execute(sql)
            return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])
        accounts = table("SELECT * FROM accounts")
        tx = table("SELECT t.*, l.is_fraud, l.pattern FROM transactions t JOIN labels l USING (txn_id) ORDER BY ts, txn_id")
    day = (tx.ts - START).dt.total_seconds() / 86400
    # Split by time, not at random: in real life you train on the past and score the future.
    split = np.where(day < 54, "train", np.where(day < 72, "val", "test"))
    facts = point_in_time(accounts, tx)
    return to_matrix(facts), tx.is_fraud.to_numpy(int), split, tx


def load_real():
    path = ARTIFACTS / "creditcard.csv"
    if not path.exists():
        urllib.request.urlretrieve(REAL_URL, path)
    df = pd.read_csv(path).sort_values("Time", kind="stable")
    y = df.pop("Class").to_numpy(int)
    df["Amount"] = np.log1p(df.Amount)
    x = df.drop(columns="Time").to_numpy(np.float32)
    position = np.arange(len(df)) / len(df)
    return x, y, np.where(position < .6, "train", np.where(position < .8, "val", "test")), None


def best_f1_threshold(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return float(thresholds[f1[:-1].argmax()])


def scores(y, p, threshold):
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold).ravel()
    precision, recall = tp / max(tp + fp, 1), tp / (tp + fn)
    return dict(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p), precision=precision,
                recall=recall, f1=2 * precision * recall / max(precision + recall, 1e-9),
                false_positive_rate=fp / (fp + tn), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                threshold=threshold)


def fit_one(name, seed, x, y, split, near, batch):
    torch.set_num_threads(1)
    positions = {s: np.flatnonzero(split == s) for s in ("train", "val")}
    if name == "graphsage":
        model, inputs = GraphSAGE(x, near), np.arange(len(x))
    else:
        if name == "pytorch_mlp_link_count":        # the simple alternative to a GNN: one hand-made graph feature
            x = np.column_stack([x, (near >= 0).sum(1)]).astype(np.float32)
        model, inputs = MLP(x.shape[1]), x
    tr, va = positions["train"], positions["val"]
    model = train(model, inputs[tr], y[tr], inputs[va], y[va], seed, batch=batch)
    return model, predict(model, inputs)


def compare(x, y, split, near, batch):
    scaler = StandardScaler().fit(x[split == "train"])        # fitted on training data only
    x = scaler.transform(x).astype(np.float32)
    val, test = split == "val", split == "test"
    report, fitted = {}, {}

    def evaluate(name, runs):
        # The threshold is chosen on validation data, then used unchanged on the test data.
        table = pd.DataFrame([dict(scores(y[test], p[test], best_f1_threshold(y[val], p[val])),
                                   val_pr_auc=average_precision_score(y[val], p[val])) for _, p in runs])
        report[name] = dict(mean=table.mean().round(4).to_dict(), std=table.std(ddof=0).round(4).to_dict(), runs=len(runs))
        fitted[name] = runs
        m, sd = report[name]["mean"], report[name]["std"]
        print(f"{name:23s} val PR-AUC {m['val_pr_auc']:.3f}  test PR-AUC {m['pr_auc']:.3f}±{sd['pr_auc']:.3f}  "
              f"P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}±{sd['f1']:.3f}  "
              f"FPR {m['false_positive_rate']:.4f}", flush=True)

    lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit(x[split == "train"], y[split == "train"])
    evaluate("logistic_regression", [(lr, lr.predict_proba(x)[:, 1])])
    # The public dataset has no device or card column, so the graph models cannot run on it.
    names = ["pytorch_mlp"] + (["pytorch_mlp_link_count", "graphsage"] if near is not None else [])
    with ProcessPoolExecutor(4) as pool:
        jobs = {n: [pool.submit(fit_one, n, seed, x, y, split, near, batch) for seed in SEEDS] for n in names}
        for name in names:
            evaluate(name, [job.result() for job in jobs[name]])
    sizes = {s: dict(payments=int((split == s).sum()), fraud=int(y[split == s].sum())) for s in ("train", "val", "test")}
    return dict(split_sizes=sizes, models=report), fitted, scaler


def main():
    ARTIFACTS.mkdir(exist_ok=True)
    real = "--real" in sys.argv
    x, y, split, tx = load_real() if real else load_synthetic()
    near = None if real else linked_payments(tx)
    result, fitted, scaler = compare(x, y, split, near, batch=2048 if real else 512)
    result["dataset"] = "ULB credit card fraud (public, real)" if real else "synthetic payments"
    if not real:
        test = split == "test"
        # Which kinds of fraud does each model catch? (seed 0)
        result["recall_by_pattern"] = {}
        for name, runs in fitted.items():
            p = runs[0][1]
            caught = tx[test].assign(caught=p[test] >= best_f1_threshold(y[split == "val"], p[split == "val"]))
            result["recall_by_pattern"][name] = caught[caught.is_fraud].groupby("pattern").caught.mean().round(3).to_dict()
        print(pd.DataFrame(result["recall_by_pattern"]).T)
        model, p = fitted["pytorch_mlp"][0]         # seed 0, fixed in advance rather than picked by test score
        p_val, y_val = p[split == "val"], y[split == "val"]
        high = best_f1_threshold(y_val, p_val)
        recall90 = float(np.quantile(p_val[y_val == 1], 0.10))   # 90% of validation fraud scores above this
        bundle = dict(state=model.state_dict(), scaler=scaler, features=FEATURES, high=high, medium=min(recall90, high))
        with open(ARTIFACTS / "risk_model.pkl", "wb") as f:
            pickle.dump(bundle, f)
    (RESULTS / f"models_{'real' if real else 'synthetic'}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
