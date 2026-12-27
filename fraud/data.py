"""Generate SYNTHETIC payment data and load it into PostgreSQL.

Run:  python -m fraud.data

Nothing here is real customer data. Amounts are in Indian rupees (INR). Fraud follows four patterns, and there are honest
look-alikes for each one (travel, new phones, big purchases, families sharing a tablet),
because fraud data without look-alikes would be far too easy.
"""
import numpy as np
import pandas as pd
import psycopg

from fraud.config import DB_ADMIN_URL

START = pd.Timestamp("2026-07-01")
DAYS = 90
COUNTRIES = ["IN", "US", "GB", "DE", "SG", "AE", "BR", "NG"]
CATEGORIES = ["groceries", "electronics", "travel", "gaming", "fashion", "gift_cards"]
NOTES = ["", "", "", "monthly order", "birthday gift", "thanks!", "invoice 4471", "for the team lunch"]

SCHEMA = """
DROP TABLE IF EXISTS labels, transactions, accounts;
CREATE TABLE accounts (
    account_id   TEXT PRIMARY KEY,
    created_at   TIMESTAMP NOT NULL,
    home_country TEXT NOT NULL
);
CREATE TABLE transactions (
    txn_id      TEXT PRIMARY KEY,
    account_id  TEXT NOT NULL REFERENCES accounts,
    ts          TIMESTAMP NOT NULL,
    amount      NUMERIC(10, 2) NOT NULL,
    merchant_id TEXT NOT NULL,
    category    TEXT NOT NULL,
    country     TEXT NOT NULL,
    device_id   TEXT NOT NULL,
    card_id     TEXT NOT NULL,
    note        TEXT NOT NULL
);
CREATE INDEX ON transactions (account_id, ts);
CREATE INDEX ON transactions (device_id);
CREATE INDEX ON transactions (card_id);
-- The answer key lives in its own table, which the agent's database user cannot read.
CREATE TABLE labels (
    txn_id   TEXT PRIMARY KEY REFERENCES transactions,
    is_fraud BOOLEAN NOT NULL,
    pattern  TEXT NOT NULL
);
DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = 'fraud_agent') THEN
        CREATE ROLE fraud_agent LOGIN PASSWORD 'fraud_agent';
    END IF;
END $$;
GRANT SELECT ON accounts, transactions TO fraud_agent;
"""


def generate(seed=7, n_accounts=2000):
    rng = np.random.default_rng(seed)
    accounts, rows = [], []
    end = START + pd.Timedelta(days=DAYS)

    def pay(acc, ts, amount, device, card, country, pattern="normal", fraud=False):
        rows.append(dict(
            account_id=acc, ts=ts, amount=round(float(max(amount, 1)), 2),
            merchant_id=f"M{rng.integers(200):03d}", category=str(rng.choice(CATEGORIES)),
            country=country, device_id=device, card_id=card,
            note=str(rng.choice(NOTES)), is_fraud=fraud, pattern=pattern))

    def other_country(home):
        return str(rng.choice([c for c in COUNTRIES if c != home]))

    # ---- honest customers ----
    people = []
    for i in range(n_accounts):
        acc = f"A{i:05d}"
        created = START - pd.Timedelta(days=float(rng.uniform(-80, 1500)))
        home = str(rng.choice(COUNTRIES, p=[.86, .02, .02, .02, .02, .02, .02, .02]))
        accounts.append(dict(account_id=acc, created_at=created, home_country=home))
        people.append(dict(acc=acc, created=created, home=home, device=f"D{i:05d}", card=f"C{i:05d}",
                           typical=float(rng.lognormal(6.4, 0.8)),  # median about 600 INR
                           rate=float(rng.uniform(0.05, 0.5))))
    # Families: groups of 2-3 customers who sometimes pay from one shared tablet.
    order = rng.permutation(n_accounts)
    for g in range(120):
        for idx in order[g * 3: g * 3 + int(rng.integers(2, 4))]:
            people[idx]["shared"] = f"DFAM{g:03d}"

    for p in people:
        first = max(START, p["created"])
        days = (end - first).total_seconds() / 86400
        n = rng.poisson(p["rate"] * days)
        times = sorted(first + pd.Timedelta(days=float(d)) for d in rng.uniform(0, days, n))
        trip = rng.uniform(0, DAYS) if rng.random() < 0.12 else None
        trip_to = other_country(p["home"])
        new_phone = rng.uniform(0, DAYS) if rng.random() < 0.15 else None
        for ts in times:
            day = (ts - START).total_seconds() / 86400
            amount = p["typical"] * rng.lognormal(0, 0.5)
            if rng.random() < 0.015:
                amount *= rng.uniform(4, 10)            # honest big purchase
            device = p["device"]
            if new_phone is not None and day > new_phone:
                device += "N"
            if "shared" in p and rng.random() < 0.4:
                device = p["shared"]
            country = trip_to if trip is not None and trip < day < trip + 7 else p["home"]
            pay(p["acc"], ts, amount, device, p["card"], country)
            if rng.random() < 0.006:                    # honest shopping spree
                for k in range(int(rng.integers(3, 6))):
                    pay(p["acc"], ts + pd.Timedelta(minutes=8 * (k + 1)),
                        p["typical"] * rng.lognormal(0, 0.5), device, p["card"], country)

    def victim():
        while True:
            p = people[rng.integers(n_accounts)]
            if p["created"] < START - pd.Timedelta(days=30) and p["rate"] > 0.15:
                return p

    def when(low=10):
        return START + pd.Timedelta(days=float(rng.uniform(low, DAYS - 1)))

    # ---- fraud 1: account takeover ----
    for i in range(110):
        p, ts = victim(), when()
        device = f"DATO{i:03d}" if rng.random() < 0.9 else p["device"]
        country = other_country(p["home"]) if rng.random() < 0.75 else p["home"]
        for k in range(int(rng.integers(1, 4))):
            amount = p["typical"] * (rng.uniform(4, 14) if rng.random() < 0.8 else rng.uniform(1, 3))
            pay(p["acc"], ts + pd.Timedelta(minutes=95 * k), amount, device, p["card"], country, "takeover", True)

    # ---- fraud 2: card testing (many tiny payments, then a large one) ----
    for i in range(35):
        p, ts = victim(), when()
        device = f"DCT{i:03d}" if rng.random() < 0.6 else p["device"]
        n = int(rng.integers(4, 11))
        for k in range(n):
            pay(p["acc"], ts + pd.Timedelta(minutes=3 * k), rng.uniform(1, 50), device, p["card"],
                p["home"], "card_testing", True)
        pay(p["acc"], ts + pd.Timedelta(minutes=3 * n + 5), p["typical"] * rng.uniform(3, 9), device,
            p["card"], p["home"], "card_testing", True)

    # ---- fraud 3: rings (new accounts sharing a device or card, ordinary-looking amounts) ----
    for r in range(40):
        ts, home = when(), "IN"
        by_card = rng.random() < 0.3
        for m in range(int(rng.integers(4, 9))):
            acc = f"R{r:02d}{m:02d}"
            created = ts - pd.Timedelta(days=float(rng.uniform(1, 25)))
            accounts.append(dict(account_id=acc, created_at=created, home_country=home))
            device = f"DR{r:02d}{m:02d}" if by_card else f"DRING{r:02d}"
            card = f"CRING{r:02d}" if by_card else f"CR{r:02d}{m:02d}"
            for k in range(int(rng.integers(1, 4))):
                pay(acc, ts + pd.Timedelta(hours=float(rng.uniform(0, 72))), 600 * rng.lognormal(0, 0.9),
                    device, card, home, "ring", True)

    df = pd.DataFrame(rows)
    # ---- fraud 4: ordinary-looking payments later disputed. No signal can catch these. ----
    normal = df.index[df.pattern == "normal"]
    quiet = rng.choice(normal, 40, replace=False)
    df.loc[quiet, ["is_fraud", "pattern"]] = [True, "disputed"]

    df["ts"] = df["ts"].dt.floor("s")
    df = df[df.ts < end].sort_values(["ts", "account_id"], kind="stable").reset_index(drop=True)
    df.insert(0, "txn_id", [f"T{i:06d}" for i in range(len(df))])
    acc_df = pd.DataFrame(accounts)
    # Names such as "RING01" above would give the answer away, so swap every id for a random one.
    for column, prefix in [("account_id", "A"), ("device_id", "D"), ("card_id", "C")]:
        names = pd.unique(pd.concat([acc_df[column], df[column]]) if column in acc_df else df[column])
        numbers = rng.choice(np.arange(10000, 100000), len(names), replace=False)
        swap = {name: f"{prefix}{n}" for name, n in zip(names, numbers)}
        df[column] = df[column].map(swap)
        if column in acc_df:
            acc_df[column] = acc_df[column].map(swap)
    acc_df["created_at"] = acc_df["created_at"].dt.floor("s")
    return acc_df, df


def load(acc_df, df, url=DB_ADMIN_URL):
    with psycopg.connect(url) as conn, conn.cursor() as cur:
        cur.execute(SCHEMA)
        for table, frame in [
            ("accounts", acc_df),
            ("transactions", df.drop(columns=["is_fraud", "pattern"])),
            ("labels", df[["txn_id", "is_fraud", "pattern"]]),
        ]:
            with cur.copy(f"COPY {table} ({', '.join(frame.columns)}) FROM STDIN") as copy:
                for row in frame.itertuples(index=False):
                    copy.write_row(row)


if __name__ == "__main__":
    acc_df, df = generate()
    load(acc_df, df)
    print(f"{len(acc_df):,} accounts, {len(df):,} payments, {df.is_fraud.sum()} fraud ({df.is_fraud.mean():.2%})")
    print(df[df.is_fraud].pattern.value_counts().to_string())
