"""The answer key: the written policies turned into code.

Only the evaluation imports this file. The agent never sees it. It has to get the same
answer by reading the policies and the evidence.
"""
SEVERITY = {"approve": 0, "hold": 1, "block": 2}


def answer_key(history, risk, group):
    """Return the correct decision and the findings that a complete report must contain."""
    findings, outcomes, policies = [], ["approve"], []

    def add(outcome, policy, *names):
        outcomes.append(outcome)
        policies.append(policy)
        findings.extend(names)

    ratio = history["amount_times_typical"]
    takeover = [name for name, present in [
        ("new_device", history["device_is_new_for_account"]),
        ("new_country", history["country_is_new_for_account"]),
        ("amount_spike", ratio != "not enough history" and ratio >= 5)] if present]
    if len(takeover) >= 2:
        add("block" if len(takeover) == 3 else "hold", "POL-02", *takeover)
    if history["payments_in_previous_hour"] >= 3:
        add("block" if history["payments_in_previous_hour"] >= 6 else "hold", "POL-03", "high_velocity")
    if group["accounts_in_group"] >= 4:
        add("block" if group["accounts_under_30_days_old"] >= 3 else "hold", "POL-04", "linked_accounts")
    if history["account_age_days"] < 14 and history["amount_inr"] > 2500:
        add("hold", "POL-05", "new_account")
    if risk["risk_band"] == "high":
        # Supporting evidence. It decides the outcome only when nothing else was found.
        findings.append("high_risk_score")
        if len(outcomes) == 1:
            add("hold", "POL-01")
    # "supported" is every finding that is true in the data, even if it did not change the decision.
    supported = set(findings) | set(takeover) | ({"new_account"} if history["account_age_days"] < 14 else set())
    return dict(decision=max(outcomes, key=SEVERITY.get), findings=findings, policies=policies, supported=sorted(supported))
