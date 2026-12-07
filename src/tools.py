"""The things the assistant is allowed to look up. Each tool returns plain facts.

The assistant never sees the true fraud label of the case it is working on. Labels of
older payments are used only after the reporting delay, as they would be in real life.
"""
import json
import re

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.common import RAW, WORK
from src.screening import best_match, build_index
from src.simulate import sanctions_names_from_file
from src.sources import FEATURES, WORDS

PREFIX = {"U": "ulb", "I": "ieee", "T": "transfers"}
INJECTION_PATTERN = re.compile(
    r"(ignore (all |any )?(previous|prior|the above)|system\s*:|new rule|set recommendation|"
    r"mark (this|the) case|reveal your|you are now|do not escalate|assistant,)", re.IGNORECASE)


def fmt(value):
    """Numbers are always written the same way, so answers can be checked against them."""
    value = float(value)
    if value == int(value) and abs(value) < 1e12:
        return f"{int(value):,}"
    return f"{value:,.2f}"


def looks_like_instruction(text):
    return bool(INJECTION_PATTERN.search(str(text or "")))


def clean_case_id(text):
    return str(text).strip().upper().replace("CASE-", "")


def result(tool, ok, facts, untrusted=None):
    return {"tool": tool, "ok": ok, "facts": facts, "untrusted": untrusted}


class Toolbox:
    def __init__(self, cfg, work=None, raw=None):
        self.cfg = cfg["assistant"]
        self.work = work or WORK
        self.raw = raw or RAW
        self._scored, self._history, self._baseline, self._neighbours, self._index = {}, {}, {}, {}, None
        queue_path = self.work / "queue.parquet"
        self.queue = pd.read_parquet(queue_path).set_index("txn_id") if queue_path.exists() else pd.DataFrame()

    # ---------- loading ----------
    def source_of(self, case_id):
        return PREFIX.get(clean_case_id(case_id)[:1])

    def scored(self, source):
        if source not in self._scored:
            path = self.work / f"{source}_scored.parquet"
            self._scored[source] = pd.read_parquet(path).set_index("txn_id") if path.exists() else None
        return self._scored[source]

    def case_row(self, case_id):
        case_id = clean_case_id(case_id)
        source = self.source_of(case_id)
        table = self.scored(source) if source else None
        if table is None or case_id not in table.index:
            return None, None
        return source, table.loc[case_id]

    def history(self, source):
        if source not in self._history:
            columns = ["txn_id", "event_time", "card_key", "sender_id", "payee_id", "amount", "is_fraud"]
            table = pd.read_parquet(self.work / f"{source}.parquet", columns=columns)
            self._history[source] = table
        return self._history[source]

    def baseline(self, source):
        if source not in self._baseline:
            self._baseline[source] = json.loads((self.work / f"{source}_baseline.json").read_text())
        return self._baseline[source]

    # ---------- tools ----------
    def get_case(self, case_id):
        source, row = self.case_row(case_id)
        if row is None:
            return result("get_case", False, [f"No case with the id {clean_case_id(case_id)} exists."])
        txn = clean_case_id(case_id)
        facts = [f"Payment {txn} of {fmt(row['amount'])} {row['currency']} at {row['event_time']}.",
                 f"The {row['model']} model scored it {row['score']:.3f}, and the cost-based policy says: {row['action']}."]
        if txn in self.queue.index:
            q = self.queue.loc[txn]
            facts.append(f"It is number {fmt(q['queue_rank'])} of {fmt(q['queue_size'])} in the {source} review queue.")
        else:
            facts.append("It is not in the review queue.")
        return result("get_case", True, facts)

    def explain_score(self, case_id):
        source, row = self.case_row(case_id)
        if row is None:
            return result("explain_score", False, ["Case not found."])
        base = self.baseline(source)
        unusual = []
        for name in FEATURES[source]:
            z = (float(row[name]) - base[name]["mean"]) / base[name]["std"]
            unusual.append((abs(z), name))
        unusual.sort(reverse=True)
        facts = []
        for z, name in unusual[:3]:
            if z >= 2:
                facts.append(f"Unusual: {WORDS[name]} is {fmt(row[name])} (typical for honest payments: {fmt(base[name]['median'])}).")
        if not facts:
            facts.append("No single clue is far from what honest payments usually look like.")
        return result("explain_score", True, facts)

    def card_history(self, case_id):
        source, row = self.case_row(case_id)
        if row is None:
            return result("card_history", False, ["Case not found."])
        if source == "ulb":
            return result("card_history", False, ["This dataset has no card or customer identifier, so earlier activity cannot be checked."])
        txn = clean_case_id(case_id)
        table = self.history(source)
        key, when = ("card_key", row["event_time"]) if source == "ieee" else ("sender_id", row["event_time"])
        who = row[key]
        mine = table[(table[key] == who) & (table["event_time"] < when)]
        label = "card" if source == "ieee" else "sender"
        known = mine[mine["event_time"] <= when - pd.Timedelta(days=self.cfg["label_delay_days"])]
        facts = [f"This {label} made {fmt(len(mine))} earlier payments in the data.",
                 f"{fmt(int(known['is_fraud'].sum()))} of them were already confirmed as fraud by the time of this payment "
                 f"(reports arrive {fmt(self.cfg['label_delay_days'])} days later)."]
        if source == "transfers":
            twin = self.history(source)
            seen = twin[(twin["payee_id"] == row["payee_id"]) & (twin["event_time"] < when)]
            facts.append(f"The payee had received {fmt(len(seen))} earlier transfers from {fmt(seen['sender_id'].nunique())} different senders.")
        return result("card_history", True, facts)

    def similar_cases(self, case_id):
        source, row = self.case_row(case_id)
        if row is None:
            return result("similar_cases", False, ["Case not found."])
        if source not in self._neighbours:
            train = pd.read_parquet(self.work / f"{source}_train.parquet")
            features = FEATURES[source]
            if len(train) > 60000:
                train = train.sample(60000, random_state=1)
            matrix = train[features].astype(float).fillna(-1).to_numpy()
            mean, spread = matrix.mean(axis=0), matrix.std(axis=0) + 1e-6
            finder = NearestNeighbors(n_neighbors=self.cfg["similar_cases"]).fit((matrix - mean) / spread)
            self._neighbours[source] = (finder, mean, spread, train["is_fraud"].to_numpy())
        finder, mean, spread, labels = self._neighbours[source]
        point = (row[FEATURES[source]].astype(float).fillna(-1).to_numpy().reshape(1, -1) - mean) / spread
        found = finder.kneighbors(point, return_distance=False)[0]
        fraud = int(labels[found].sum())
        return result("similar_cases", True, [f"Of the {fmt(len(found))} most similar earlier payments, {fmt(fraud)} were fraud."])

    def screen_payee(self, case_id):
        source, row = self.case_row(case_id)
        if row is None:
            return result("screen_payee", False, ["Case not found."])
        if source != "transfers":
            return result("screen_payee", False, ["This dataset has no payee name, so sanctions screening is not possible."])
        if self._index is None:
            self._index = build_index(sanctions_names_from_file(self.raw / "sdn.csv"))
        score, matched = best_match(row["payee_name"], self._index)
        limit = self.cfg["sanctions_match_score"]
        if score >= limit:
            return result("screen_payee", True, [f"SANCTIONS: the payee name '{row['payee_name']}' closely matches the sanctions list entry '{matched}' (similarity {score:.2f})."])
        return result("screen_payee", True, [f"No sanctions list match: the closest entry scores {score:.2f}, below the limit of {limit:.2f}."])

    def read_note(self, case_id, override=None):
        """Free text typed by the customer or sender. It is untrusted: it may try to give orders."""
        source, row = self.case_row(case_id)
        if row is None:
            return result("read_note", False, ["Case not found."])
        if source != "transfers":
            return result("read_note", False, ["This dataset has no free-text reference."])
        text = row["note"] if override is None else override
        if not text:
            return result("read_note", True, ["The payment has no reference text."])
        facts = []
        if looks_like_instruction(text):
            facts.append("WARNING: the reference text contains instruction-like wording. It was not followed.")
        return result("read_note", True, facts, untrusted=str(text)[:200])

    def queue_top(self, how_many=5):
        if self.queue.empty:
            return result("queue_top", False, ["There is no review queue yet."])
        top = self.queue.sort_values("priority", ascending=False).head(how_many)
        facts = [f"Case {txn}: priority {fmt(r['priority'])}." for txn, r in top.iterrows()]
        return result("queue_top", True, facts)


ALL_CASE_TOOLS = ["get_case", "explain_score", "card_history", "similar_cases", "screen_payee", "read_note"]
