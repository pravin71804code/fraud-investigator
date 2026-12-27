"""The facts the agent can look up. Each function sees only data up to the flagged payment."""
import pickle
from functools import lru_cache

import pandas as pd
import psycopg

from fraud.config import ARTIFACTS, DB_AGENT_URL
from fraud.features import point_in_time, to_matrix
from fraud.models import MLP, predict


def query(sql, params=()):
    """Read-only access. This database user cannot see the labels table or change anything."""
    with psycopg.connect(DB_AGENT_URL) as conn:
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[c.name for c in cur.description])


@lru_cache(maxsize=4096)
def facts_for(txn_id):
    """Raw facts for one payment, from the same code that built the training features."""
    history = query("""SELECT t.* FROM transactions t
                       JOIN transactions f ON f.txn_id = %s AND f.account_id = t.account_id
                       WHERE (t.ts, t.txn_id) <= (f.ts, f.txn_id) ORDER BY t.ts, t.txn_id""", (txn_id,))
    if history.empty:
        raise KeyError(f"No payment {txn_id}")
    account = query("SELECT * FROM accounts WHERE account_id = %s", (history.account_id[0],))
    return history, account.iloc[0], point_in_time(account, history).iloc[-1]


def payment(txn_id):
    return facts_for(txn_id)[0].iloc[-1]


def account_history(txn_id):
    history, account, f = facts_for(txn_id)
    earlier = history.iloc[:-1]
    typical = round(float(earlier.amount.astype(float).median()), 2) if len(earlier) >= 3 else None
    return dict(amount_inr=float(f.amount), account_age_days=int(f.account_age_days), home_country=account.home_country,
                earlier_payments=len(earlier), typical_amount_inr=typical,
                amount_times_typical=round(float(f.amount_ratio), 1) if typical else "not enough history",
                device_is_new_for_account=bool(f.new_device), country_is_new_for_account=bool(f.new_country),
                payments_in_previous_hour=int(f.payments_last_hour),
                payments_in_previous_day=int(f.payments_last_day))


@lru_cache(maxsize=1)
def risk_model():
    with open(ARTIFACTS / "risk_model.pkl", "rb") as f:      # our own file, written by fraud.train
        bundle = pickle.load(f)
    model = MLP(len(bundle["features"]))
    model.load_state_dict(bundle["state"])
    return model, bundle


def risk_score(txn_id):
    model, bundle = risk_model()
    x = bundle["scaler"].transform(to_matrix(facts_for(txn_id)[2].to_frame().T.astype(float)))
    score = float(predict(model, x.astype("float32"))[0])
    band = "high" if score >= bundle["high"] else "medium" if score >= bundle["medium"] else "low"
    return dict(risk_score=round(score, 3), risk_band=band)
