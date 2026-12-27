"""Measure the agent on labelled cases, with policy search (RAG) and the graph switched on and off.

Run:  python -m fraud.evaluate --split dev       (for trying out prompts)
      python -m fraud.evaluate --split test      (for reported results: do not tune on these)

The correct answers come from fraud/rules.py, which applies the written policies in code.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import psycopg

from fraud import graph, tools
from fraud.agent import investigate
from fraud.config import DB_ADMIN_URL, LLM_MODEL, RESULTS
from fraud.data import START
from fraud.rules import answer_key

CONFIGS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}   # (RAG, graph)
PERIOD = {"dev": (54, 72), "test": (72, 90)}        # days. The risk model trained on days 0 to 54.


def true_answer(txn_id):
    p = tools.payment(txn_id)
    return answer_key(tools.account_history(txn_id), tools.risk_score(txn_id), graph.linked_accounts(p.account_id, p.ts))


def pick_cases(split, per_decision=16, seed=1):
    """Equal numbers of approve, hold and block cases, spread over the policies that decide them."""
    start, end = (START + pd.Timedelta(days=d) for d in PERIOD[split])
    with psycopg.connect(DB_ADMIN_URL) as conn:
        # Honest payments that look odd make harder approvals, so half the honest pool is payments
        # on a shared device, on a device's first use, or from an unusual country.
        ids = [r[0] for r in conn.execute("""
            WITH p AS (SELECT t.txn_id, l.is_fraud, t.country <> a.home_country
                              OR (SELECT count(DISTINCT account_id) FROM transactions d WHERE d.device_id = t.device_id) > 1
                              OR NOT EXISTS (SELECT FROM transactions e WHERE e.account_id = t.account_id
                                             AND e.device_id = t.device_id AND e.ts < t.ts) AS odd
                       FROM transactions t JOIN labels l USING (txn_id) JOIN accounts a USING (account_id)
                       WHERE t.ts >= %s AND t.ts < %s)
            (SELECT txn_id FROM p WHERE is_fraud ORDER BY md5(txn_id))
            UNION ALL (SELECT txn_id FROM p WHERE NOT is_fraud AND odd ORDER BY md5(txn_id) LIMIT 300)
            UNION ALL (SELECT txn_id FROM p WHERE NOT is_fraud AND NOT odd ORDER BY md5(txn_id) LIMIT 300)""", (start, end))]
        truth = dict(conn.execute("SELECT txn_id, is_fraud FROM labels WHERE txn_id = ANY(%s)", (ids,)))
    cases = []
    for t in ids:
        account = tools.payment(t).account_id
        cases.append(dict(txn_id=t, account=account, is_fraud=truth[t], **true_answer(t)))
    # One payment per account for each decision, so that a single fraud burst cannot fill the test set.
    pool = pd.DataFrame(cases).sample(frac=1, random_state=seed).drop_duplicates(["account", "decision"])
    pool["why"] = [" ".join(p) or "-".join(s) or "nothing" for p, s in zip(pool.policies, pool.supported)]
    # Take one case from each reason in turn, so that the common reasons do not crowd out the rest.
    pool["turn"] = pool.groupby(["decision", "why"]).cumcount()
    picked = pool.sort_values("turn", kind="stable").groupby("decision").head(per_decision)
    return picked.drop(columns=["turn", "account"]).to_dict("records")


def grade(case, result):
    # Findings the agent looked at and cleared (outcome "approve") are not accusations, so they don't count.
    said = {f["type"] for f in result["findings"] if f["outcome"] != "approve"}
    need, supported = set(case["findings"]), set(case["supported"])
    return dict(
        correct=result["decision"] == case["decision"],
        missed=result["decision"] == "approve" and case["decision"] != "approve",
        false_alarm=result["decision"] != "approve" and case["decision"] == "approve",
        evidence_completeness=len(said & need) / len(need) if need else np.nan,
        evidence_supported=len(said & supported) / len(said) if said else np.nan,
        invalid=bool(result.get("invalid")))


def summarise(rows):
    df = pd.DataFrame(rows)
    out = dict(cases=len(df), decision_accuracy=df.correct.mean())
    for d in ("approve", "hold", "block"):
        out[f"accuracy_on_{d}"] = df[df.expected == d].correct.mean()
    out |= dict(missed_rate=df[df.expected != "approve"].missed.mean(),
                false_alarm_rate=df[df.expected == "approve"].false_alarm.mean(),
                evidence_completeness=df.evidence_completeness.mean(), evidence_supported=df.evidence_supported.mean(),
                median_seconds=df.seconds.median(), mean_tokens_in=df.tokens_in.mean(), mean_tokens_out=df.tokens_out.mean(),
                mean_cost_inr=df.cost_inr.mean(), invalid_reports=int(df.invalid.sum()))
    return {k: round(float(v), 6 if "cost" in k else 3) for k, v in out.items()}


def difference(rows_a, rows_b, rounds=5000):
    """How much better b is than a, with a 95% interval from resampling the same cases for both."""
    a = {r["txn_id"]: r["correct"] for r in rows_a}
    d = np.array([r["correct"] - a[r["txn_id"]] for r in rows_b], dtype=float)
    means = np.random.default_rng(0).choice(d, (rounds, len(d))).mean(1)
    return dict(accuracy_gain=round(d.mean(), 3), low=round(np.quantile(means, .025), 3), high=round(np.quantile(means, .975), 3))


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--split", choices=PERIOD, default="dev")
    args.add_argument("--configs", default="ABCD")
    args.add_argument("--per-decision", type=int, default=16)
    args.add_argument("--workers", type=int, default=2)
    args.add_argument("--partial", action="store_true", help="call no model: report on the cases finished so far")
    args = args.parse_args()
    cases = pick_cases(args.split, args.per_decision)
    tag = f"agent_{args.split}_{LLM_MODEL.replace('/', '-').replace(':', '-')}"
    log = RESULTS / f"{tag}.jsonl"                  # every run is saved, so an interrupted evaluation can resume
    done = {(r["config"], r["txn_id"]): r for r in map(json.loads, log.read_text().splitlines())} if log.exists() else {}

    def run(job):
        config, case = job
        if (config, case["txn_id"]) not in done:
            result = investigate(case["txn_id"], *CONFIGS[config])
            row = dict(config=config, expected=case["decision"], why=case["why"], is_fraud=case["is_fraud"], **result, **grade(case, result))
            with log.open("a") as f:
                f.write(json.dumps(row, default=str) + "\n")
            done[config, case["txn_id"]] = row
        return done[config, case["txn_id"]]

    planned = len(cases)
    if args.partial:                                # only cases finished in every configuration, to compare like with like
        cases = [c for c in cases if all((k, c["txn_id"]) in done for k in args.configs)]
    # Case by case, not configuration by configuration, so a busy computer slows all four equally.
    jobs = [(c, case) for case in cases for c in args.configs]
    with ThreadPoolExecutor(args.workers) as pool:
        rows = list(pool.map(run, jobs))
    by_config = {c: [r for r in rows if r["config"] == c] for c in args.configs}
    summary = {c: summarise(r) for c, r in by_config.items()}
    # What if we skipped the agent, and only used the risk score? high = block, medium = hold.
    simple = {"high": "block", "medium": "hold", "low": "approve"}
    baseline = np.mean([simple[tools.risk_score(c["txn_id"])["risk_band"]] == c["decision"] for c in cases])
    report = dict(model=LLM_MODEL, split=args.split, cases_finished=len(cases), cases_planned=planned, configurations=summary, risk_score_only_accuracy=round(float(baseline), 3),
                  gains={f"{b} over {a}": difference(by_config[a], by_config[b])
                         for a, b in ("AB", "AC", "AD", "BD", "CD") if a in by_config and b in by_config})
    (RESULTS / f"{tag}.json").write_text(json.dumps(report, indent=2))
    print(pd.DataFrame(summary).to_string())
    print("risk score only:", report["risk_score_only_accuracy"])
    print(json.dumps(report["gains"], indent=1))


if __name__ == "__main__":
    main()
