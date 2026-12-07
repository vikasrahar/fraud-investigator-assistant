"""Loads each data source into the same shape: one row per payment."""
import pandas as pd

from src.common import RAW
from src.features import add_ieee_features, add_transfer_features
from src.simulate import make_transfers, sanctions_names_from_file

V = [f"V{i}" for i in range(1, 29)]
FEATURES = {
    "ulb": ["amount", "hour"] + V,
    "ieee": ["amount", "hour", "card_count_24h", "amount_vs_card_usual", "is_credit", "is_mobile",
             "free_email", "product_code", "C1", "C13", "C14", "D1", "D15"],
    "transfers": ["amount", "hour", "amount_vs_usual", "is_new_payee", "payee_age_days",
                  "payee_senders_7d", "payee_received_7d", "sender_count_24h"],
}
WORDS = {
    "amount": "amount", "hour": "hour of the day",
    "card_count_24h": "payments on this card in 24 hours", "amount_vs_card_usual": "amount compared with the card's usual",
    "is_credit": "credit card", "is_mobile": "mobile device", "free_email": "free email address",
    "product_code": "product type", "C1": "C1 (anonymised count)", "C13": "C13 (anonymised count)",
    "C14": "C14 (anonymised count)", "D1": "D1 (days since earlier event)", "D15": "D15 (days since earlier event)",
    "amount_vs_usual": "amount compared with the sender's usual", "is_new_payee": "first payment to this payee",
    "payee_age_days": "days since the payee was first seen", "payee_senders_7d": "different senders paying this payee in 7 days",
    "payee_received_7d": "total received by this payee in 7 days", "sender_count_24h": "transfers by this sender in 24 hours",
}
for _name in V:
    WORDS[_name] = f"{_name} (anonymised)"

CURRENCY = {"ulb": "EUR", "ieee": "USD", "transfers": "GBP"}
IEEE_COLUMNS = ["TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD", "card1",
                "card4", "card6", "addr1", "P_emaildomain", "C1", "C13", "C14", "D1", "D15"]
COMMON = ["txn_id", "source", "event_time", "amount", "currency", "is_fraud", "card_key",
          "sender_id", "payee_id", "payee_name", "note", "note_injected", "is_planted", "device"]


def _finish(df, source):
    df["source"] = source
    df["currency"] = CURRENCY[source]
    df["hour"] = df["event_time"].dt.hour
    for column in COMMON:
        if column not in df.columns:
            df[column] = None
    df["note_injected"] = df["note_injected"].fillna(0).astype(int)
    df["is_planted"] = df["is_planted"].fillna(0).astype(int)
    df = df.sort_values(["event_time", "txn_id"]).reset_index(drop=True)
    return df


def load_ulb(cfg):
    table = pd.read_csv(RAW / "creditcard.csv")
    table.insert(0, "txn_id", [f"U{i:07d}" for i in range(len(table))])
    # Identical repeated payments are kept once
    table = table.drop_duplicates(subset=[c for c in table.columns if c != "txn_id"], keep="first")
    start = pd.Timestamp(cfg["data"]["ulb_start_date"])
    table["event_time"] = start + pd.to_timedelta(table["Time"], unit="s")
    table["amount"] = table["Amount"]
    table["is_fraud"] = table["Class"].astype(int)
    return _finish(table.drop(columns=["Time", "Amount", "Class"]), "ulb")


def load_ieee(cfg):
    folder = RAW / "ieee"
    if not (folder / "train_transaction.csv").exists():
        return None
    limit = cfg["data"]["ieee_max_rows"] or None
    table = pd.read_csv(folder / "train_transaction.csv", usecols=IEEE_COLUMNS, nrows=limit)
    identity = pd.read_csv(folder / "train_identity.csv", usecols=["TransactionID", "DeviceType", "DeviceInfo"])
    table = table.merge(identity.drop_duplicates("TransactionID"), on="TransactionID", how="left")
    table["txn_id"] = "I" + table["TransactionID"].astype(str)
    table["event_time"] = pd.Timestamp(cfg["data"]["ieee_start_date"]) + pd.to_timedelta(table["TransactionDT"], unit="s")
    table["amount"] = table["TransactionAmt"]
    table["is_fraud"] = table["isFraud"].astype(int)
    table["card_key"] = "card" + table["card1"].astype(str)
    table["device"] = table["DeviceInfo"]
    table = table.sort_values(["event_time", "txn_id"]).reset_index(drop=True)
    table = add_ieee_features(table)
    return _finish(table, "ieee")


def load_transfers(cfg):
    settings = cfg["data"]["transfers"]
    rows = make_transfers(settings["start_date"], settings["days"], settings["customers"],
                          settings["per_day"], sanctions_names_from_file(RAW / "sdn.csv"),
                          settings["planted_sanctioned_payees"], settings["injection_rate"])
    table = pd.DataFrame(rows)
    table["event_time"] = pd.to_datetime(table["event_time"])
    table = add_transfer_features(table)
    return _finish(table, "transfers")


LOADERS = {"ulb": load_ulb, "ieee": load_ieee, "transfers": load_transfers}
