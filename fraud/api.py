"""HTTP API.   Run:  uvicorn fraud.api:app --port 8000   then open http://localhost:8000/docs"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from fraud import graph, tools
from fraud.agent import investigate

app = FastAPI(title="Fraud investigator (synthetic data)")


class Ask(BaseModel):
    txn_id: str
    use_rag: bool = True
    use_graph: bool = True


def find(txn_id):
    try:
        return tools.payment(txn_id)
    except KeyError:
        raise HTTPException(404, f"No payment {txn_id}")


@app.get("/score/{txn_id}")
def score(txn_id: str):
    """Fast path: only the PyTorch model, with no language model involved."""
    find(txn_id)
    return tools.risk_score(txn_id)


@app.get("/payments/{txn_id}")
def payment(txn_id: str):
    """The payment and all measured evidence."""
    p = find(txn_id)
    return dict(payment={k: str(v) for k, v in p.items()}, history=tools.account_history(txn_id),
                risk=tools.risk_score(txn_id), linked=graph.linked_accounts(p.account_id, p.ts))


@app.post("/investigate")
def run(ask: Ask):
    """Slow path: the full agent."""
    find(ask.txn_id)
    return investigate(ask.txn_id, ask.use_rag, ask.use_graph)
