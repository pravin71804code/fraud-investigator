"""Demo screen.   Run:  streamlit run fraud/app.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))     # streamlit runs this file directly

import pandas as pd
import streamlit as st
from openai import RateLimitError

from fraud import graph, tools
from fraud.agent import investigate
from fraud.config import LLM_MODEL, RESULTS

st.set_page_config(page_title="Fraud investigator", layout="wide")
st.title("Fraud investigator")
st.caption(f"All payments are synthetic. Agent model: {LLM_MODEL}")
check, results = st.tabs(["Investigate a payment", "Results"])


def draw_links(account_id, as_of):
    """Draw the accounts around this one, and the devices and cards they share."""
    g = graph.full_graph()
    linked = graph.linked_accounts(account_id, as_of)
    lines = ["graph { layout=neato; overlap=false; node [style=filled, fontname=Helvetica, fontsize=11];"]
    for acc in linked["account_ids"]:
        color = "#f4b6b6" if acc == account_id else "#d6e4f5"
        lines.append(f'"{acc}" [shape=ellipse, fillcolor="{color}"];')
        for thing in g.neighbors(acc):
            if g[acc][thing]["first"] <= as_of:
                lines.append(f'"{thing}" [shape=box, fillcolor="#eeeeee"]; "{acc}" -- "{thing}";')
    return linked, "\n".join(dict.fromkeys(lines)) + "}"


with check:
    recent = tools.query("SELECT txn_id, account_id, ts, amount, country FROM transactions ORDER BY ts DESC LIMIT 200")
    left, right = st.columns([1, 2])
    txn_id = left.text_input("Payment ID", st.query_params.get("txn", recent.txn_id[0])).strip()
    use_rag = left.checkbox("Policy search (RAG)", True)
    use_graph = left.checkbox("Account graph", True)
    go = left.button("Investigate", type="primary")
    with left.expander("Recent payments"):
        st.dataframe(recent, hide_index=True)
    try:
        p = tools.payment(txn_id)
    except KeyError:
        right.error(f"There is no payment {txn_id}.")
        st.stop()

    history, risk = tools.account_history(txn_id), tools.risk_score(txn_id)
    a, b, c, d = right.columns(4)
    a.metric("Amount", f"₹{p.amount:,}")
    b.metric("Risk score", risk["risk_score"], risk["risk_band"], delta_color="off", delta_arrow="off")
    c.metric("Account age", f"{history['account_age_days']} days")
    d.metric("Payments in last hour", history["payments_in_previous_hour"])
    linked, dot = draw_links(p.account_id, p.ts)
    right.write(f"**Linked accounts:** {linked['accounts_in_group']} in this group, "
                f"{linked['accounts_under_30_days_old']} under 30 days old")
    right.graphviz_chart(dot)

    if go:
        try:
            with st.spinner("The agent is investigating"):
                r = investigate(txn_id, use_rag, use_graph)
        except RateLimitError:
            st.error(f"The request limit for {LLM_MODEL} is used up. Try later, or set another LLM_MODEL in .env.")
            st.stop()
        {"approve": st.success, "hold": st.warning, "block": st.error}[r["decision"]](f"Decision: {r['decision'].upper()}")
        st.write(r["summary"])
        one, two = st.columns([3, 2])
        one.write("**Findings**")
        one.table(pd.DataFrame(r["findings"], columns=["type", "measured", "policy", "comparison", "outcome"]).set_index("type"))
        two.write(f"**Steps** ({r['seconds']} s, {r['tokens_in'] + r['tokens_out']} tokens)")
        for step in r["steps"]:
            with two.expander(step["tool"]):
                try:
                    st.json(json.loads(step["result"]))
                except json.JSONDecodeError:
                    st.write(step["result"])

with results:
    for name, title in [("models_synthetic", "Fraud models, synthetic data"), ("models_real", "Fraud models, public real data")]:
        path = RESULTS / f"{name}.json"
        if path.exists():
            rows = {k: v["mean"] for k, v in json.loads(path.read_text())["models"].items()}
            st.subheader(title)
            st.dataframe(pd.DataFrame(rows).T[["pr_auc", "precision", "recall", "f1", "false_positive_rate"]])
    for path in sorted(RESULTS.glob("agent_test_*.json")):
        report = json.loads(path.read_text())
        st.subheader(f"Agent, {report['model']}")
        st.caption("A: no policy search, no graph. B: policy search. C: graph. D: both.")
        st.dataframe(pd.DataFrame(report["configurations"]).T)
