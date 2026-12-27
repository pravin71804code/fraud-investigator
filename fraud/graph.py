"""Account graph: accounts are linked when they have paid with the same device or card."""
from functools import lru_cache

import networkx as nx
import psycopg

from fraud.config import DB_AGENT_URL


@lru_cache(maxsize=1)
def full_graph():
    """Two kinds of node: accounts, and the devices/cards they used. Edges remember first use."""
    g = nx.Graph()
    with psycopg.connect(DB_AGENT_URL) as conn:
        for acc, created in conn.execute("SELECT account_id, created_at FROM accounts"):
            g.add_node(acc, created=created)
        for column in ("device_id", "card_id"):
            for acc, thing, first in conn.execute(
                    f"SELECT account_id, {column}, min(ts) FROM transactions GROUP BY 1, 2"):
                g.add_edge(acc, thing, first=first, kind=column.removesuffix("_id"))
    return g


def linked_accounts(account_id, as_of):
    """The group of accounts reachable through shared devices or cards, as known at `as_of`."""
    g = full_graph()
    known = nx.subgraph_view(g, filter_edge=lambda a, b: g[a][b]["first"] <= as_of)
    group = nx.node_connected_component(known, account_id)
    accounts = sorted(n for n in group if "created" in g.nodes[n])
    ages = [(as_of - g.nodes[a]["created"]).days for a in accounts]
    shared = sorted(n for n in group if "created" not in g.nodes[n] and known.degree(n) > 1)
    kinds = {n: next(iter(g[n].values()))["kind"] for n in shared}
    return dict(accounts_in_group=len(accounts), accounts_under_30_days_old=sum(a < 30 for a in ages),
                shared_devices=[n for n in shared if kinds[n] == "device"],
                shared_cards=[n for n in shared if kinds[n] == "card"], account_ids=accounts[:10])
