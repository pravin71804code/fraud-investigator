"""Features for the risk model.

Every feature for a payment uses only that account's EARLIER payments. Using later ones
would leak the future into training and make the test scores look better than they are.

Device and card sharing between accounts is deliberately not a feature. That signal is
left to the graph tool, so the evaluation can measure what the graph adds.
"""
import numpy as np
import pandas as pd

FEATURES = ["log_amount", "log_amount_ratio", "new_device", "new_country", "payments_last_hour",
            "payments_last_day", "log_account_age", "log_hours_since_last", "night"]


def point_in_time(acc_df, df):
    """Return one row of raw facts per payment, in the same order as df."""
    created = acc_df.set_index("account_id").created_at
    out = {}
    for acc, group in df.groupby("account_id", sort=False):
        group = group.sort_values(["ts", "txn_id"])
        ts = group.ts.to_numpy()
        amounts = group.amount.astype(float).to_numpy()
        devices, countries = set(), set()
        for i, row in enumerate(group.itertuples()):
            earlier = ts[:i]
            typical = float(np.median(amounts[:i])) if i >= 3 else None    # needs 3 payments to mean anything
            out[row.Index] = dict(
                amount=amounts[i],
                amount_ratio=amounts[i] / typical if typical else 1.0,
                new_device=int(i > 0 and row.device_id not in devices),
                new_country=int(i > 0 and row.country not in countries),
                payments_last_hour=int((earlier > ts[i] - np.timedelta64(1, "h")).sum()),
                payments_last_day=int((earlier > ts[i] - np.timedelta64(1, "D")).sum()),
                account_age_days=max((row.ts - created[acc]).total_seconds() / 86400, 0),
                hours_since_last=(ts[i] - ts[i - 1]) / np.timedelta64(1, "h") if i else 24 * 90,
                hour=row.ts.hour)
            devices.add(row.device_id)
            countries.add(row.country)
    return pd.DataFrame.from_dict(out, orient="index").loc[df.index]


def to_matrix(facts):
    """Turn raw facts into model inputs. Logs tame the long tails of money and time."""
    x = pd.DataFrame(index=facts.index)
    x["log_amount"] = np.log1p(facts.amount)
    x["log_amount_ratio"] = np.log(facts.amount_ratio.clip(lower=1e-3))
    x["new_device"] = facts.new_device
    x["new_country"] = facts.new_country
    x["payments_last_hour"] = facts.payments_last_hour
    x["payments_last_day"] = facts.payments_last_day
    x["log_account_age"] = np.log1p(facts.account_age_days)
    x["log_hours_since_last"] = np.log1p(facts.hours_since_last)
    x["night"] = (facts.hour < 6).astype(int)
    return x[FEATURES].to_numpy(dtype=np.float32)


def linked_payments(df, k=8):
    """For each payment, the latest earlier payment of up to k OTHER accounts on the same device or card.

    Returns positions into df, padded with -1, for GraphSAGE. df must be in time order.
    """
    latest = {}                                     # device or card -> {account: position of its latest payment}
    near = np.full((len(df), k), -1, dtype=np.int64)
    for i, row in enumerate(df.itertuples()):
        found = {}
        for thing in (row.device_id, row.card_id):
            users = latest.setdefault(thing, {})
            found |= {acc: pos for acc, pos in users.items() if acc != row.account_id}
            users[row.account_id] = i
        newest = sorted(found.values(), reverse=True)[:k]
        near[i, :len(newest)] = newest
    return near
