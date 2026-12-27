"""Fast tests that need no database and no language model.   Run:  pytest"""
import numpy as np
import pandas as pd
import pytest

from fraud.agent import attach_evidence
from fraud.features import linked_payments, point_in_time
from fraud.models import GraphSAGE
from fraud.policy_search import load_policies
from fraud.rules import answer_key

QUIET = dict(amount_inr=500, account_age_days=400, amount_times_typical=1.0, device_is_new_for_account=False,
             country_is_new_for_account=False, payments_in_previous_hour=0)
LOW, HIGH = dict(risk_band="low"), dict(risk_band="high")
ALONE = dict(accounts_in_group=1, accounts_under_30_days_old=0)


@pytest.mark.parametrize("change, risk, group, expected", [
    ({}, LOW, ALONE, "approve"),
    (dict(country_is_new_for_account=True), LOW, ALONE, "approve"),                      # travel
    (dict(country_is_new_for_account=True, device_is_new_for_account=True), LOW, ALONE, "hold"),
    (dict(country_is_new_for_account=True, device_is_new_for_account=True, amount_times_typical=5), LOW, ALONE, "block"),
    (dict(payments_in_previous_hour=2), LOW, ALONE, "approve"),
    (dict(payments_in_previous_hour=3), LOW, ALONE, "hold"),
    (dict(payments_in_previous_hour=6), LOW, ALONE, "block"),
    ({}, LOW, dict(accounts_in_group=3, accounts_under_30_days_old=3), "approve"),       # family
    ({}, LOW, dict(accounts_in_group=4, accounts_under_30_days_old=2), "hold"),
    ({}, LOW, dict(accounts_in_group=4, accounts_under_30_days_old=3), "block"),
    (dict(account_age_days=13, amount_inr=2501), LOW, ALONE, "hold"),
    (dict(account_age_days=13, amount_inr=2500), LOW, ALONE, "approve"),
    ({}, HIGH, ALONE, "hold"),                                                           # never a block by itself
    (dict(amount_times_typical="not enough history"), LOW, ALONE, "approve"),
])
def test_answer_key_follows_the_policies(change, risk, group, expected):
    assert answer_key(QUIET | change, risk, group)["decision"] == expected


def payments(rows):
    df = pd.DataFrame(rows, columns=["account_id", "minute", "amount", "device_id", "card_id"])
    df["ts"] = pd.Timestamp("2026-07-10") + pd.to_timedelta(df.minute, unit="min")
    df["txn_id"] = [f"T{i}" for i in range(len(df))]
    return df.assign(country="IN")


def test_features_ignore_later_payments():
    df = payments([("A", 0, 10, "D1", "C1"), ("A", 5, 10, "D1", "C1"), ("A", 10, 10, "D1", "C1"), ("A", 15, 90, "D2", "C1")])
    accounts = pd.DataFrame(dict(account_id=["A"], created_at=[pd.Timestamp("2026-01-01")]))
    full = point_in_time(accounts, df)
    pd.testing.assert_frame_equal(full.iloc[:3], point_in_time(accounts, df.iloc[:3]))
    last = full.iloc[3]
    assert (last.amount_ratio, last.new_device, last.payments_last_hour) == (9, 1, 3)


def test_graph_links_point_only_backwards_and_to_other_accounts():
    df = payments([("A", 0, 1, "D1", "C1"), ("A", 1, 1, "D1", "C1"), ("B", 2, 1, "D1", "C2"), ("C", 3, 1, "D9", "C2")])
    near = linked_payments(df, k=2)
    assert near.tolist() == [[-1, -1], [-1, -1], [1, -1], [2, -1]]


def test_later_payments_do_not_change_a_graphsage_score():
    import torch
    x, near = np.random.rand(3, 4).astype("float32"), np.array([[-1], [0], [1]])
    model = GraphSAGE(x, near)
    before = model(torch.tensor([1]))
    model.x[2] += 100                               # payment 2 comes later, so payment 1 must not notice
    assert torch.equal(before, model(torch.tensor([1])))


def test_evidence_comes_from_tools_not_from_the_model():
    got = attach_evidence([dict(type="high_velocity"), dict(type="new_device")], [dict(payments_in_previous_hour=7)])
    assert [g["measured"] for g in got] == ["payments_in_previous_hour = 7", "device_is_new_for_account = not looked up"]


def test_every_policy_is_loaded_whole():
    policies = load_policies()
    assert sorted(policies) == [f"POL-{i:02d}" for i in range(1, 13)]
    assert "2,500 INR" in policies["POL-05"]
