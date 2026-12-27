"""Tests against the loaded database. They are skipped if PostgreSQL is not running."""
import numpy as np
import psycopg
import pytest

from fraud import graph, tools
from fraud.config import DB_ADMIN_URL, DB_AGENT_URL

try:
    psycopg.connect(DB_ADMIN_URL, connect_timeout=2).close()
except psycopg.OperationalError:
    pytest.skip("PostgreSQL is not running", allow_module_level=True)


def test_agent_cannot_read_the_answers_or_write():
    for sql in ("SELECT * FROM labels", "DELETE FROM transactions"):
        with psycopg.connect(DB_AGENT_URL) as conn, pytest.raises(psycopg.errors.InsufficientPrivilege):
            conn.execute(sql)


def test_live_features_match_training_features():
    from fraud.features import to_matrix
    from fraud.train import load_synthetic
    x, _, _, tx = load_synthetic()
    for i in np.random.default_rng(0).choice(len(tx), 25, replace=False):
        live = to_matrix(tools.facts_for(tx.txn_id[i])[2].to_frame().T.astype(float))[0]
        np.testing.assert_allclose(live, x[i], rtol=1e-5)


def test_graph_shows_a_ring_only_after_it_forms():
    acc, first, last = tools.query("""
        SELECT t.account_id, min(t.ts), max(t.ts) FROM transactions t JOIN
          (SELECT device_id FROM transactions GROUP BY 1 HAVING count(DISTINCT account_id) >= 6 LIMIT 1) d USING (device_id)
        GROUP BY 1 ORDER BY 2 LIMIT 1""").iloc[0]
    import pandas as pd
    assert graph.linked_accounts(acc, first)["accounts_in_group"] == 1
    assert graph.linked_accounts(acc, first + pd.Timedelta(days=5))["accounts_in_group"] >= 6
