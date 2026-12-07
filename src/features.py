"""Clues built from the current payment and earlier ones only (never from the future)."""
from collections import Counter, deque

import numpy as np
import pandas as pd

DAY = 24 * 3600


def _seconds(times):
    return times.astype("int64").to_numpy() // 10**9 if str(times.dtype).startswith("datetime64") \
        else times.to_numpy()


def count_in_window(keys, times, seconds):
    """For each payment: how many with the same key happened in the last `seconds`, including itself.
    The table must already be sorted by time."""
    keys = pd.Series(keys).fillna("unknown").astype(str).reset_index(drop=True)
    t_all = np.asarray(times, dtype="int64")
    result = np.zeros(len(keys))
    for _, rows in keys.groupby(keys).indices.items():
        t = t_all[rows]
        start = np.searchsorted(t, t - seconds, side="left")
        result[rows] = np.arange(len(t)) - start + 1
    return result


def sum_in_window(keys, times, values, seconds):
    keys = pd.Series(keys).fillna("unknown").astype(str).reset_index(drop=True)
    t_all = np.asarray(times, dtype="int64")
    v_all = np.asarray(values, dtype=float)
    result = np.zeros(len(keys))
    for _, rows in keys.groupby(keys).indices.items():
        t, running = t_all[rows], np.cumsum(v_all[rows])
        start = np.searchsorted(t, t - seconds, side="left")
        before = np.where(start > 0, running[np.maximum(start - 1, 0)], 0.0)
        result[rows] = running - before
    return result


def distinct_in_window(keys, others, times, seconds):
    """How many different `others` were seen with the same key in the last `seconds`."""
    keys = pd.Series(keys).fillna("unknown").astype(str).reset_index(drop=True)
    others = pd.Series(others).fillna("unknown").astype(str).reset_index(drop=True).to_numpy()
    t_all = np.asarray(times, dtype="int64")
    result = np.zeros(len(keys))
    for _, rows in keys.groupby(keys).indices.items():
        waiting, seen = deque(), Counter()
        for row in rows:
            waiting.append(row)
            seen[others[row]] += 1
            while t_all[waiting[0]] < t_all[row] - seconds:
                old = waiting.popleft()
                seen[others[old]] -= 1
                if seen[others[old]] == 0:
                    del seen[others[old]]
            result[row] = len(seen)
    return result


def earlier_average_ratio(keys, values):
    """Amount divided by this key's average over earlier payments. 1.0 when there are none."""
    keys = pd.Series(keys).fillna("unknown").astype(str).reset_index(drop=True)
    values = pd.Series(np.asarray(values, dtype=float))
    total_before = values.groupby(keys).cumsum() - values
    number_before = values.groupby(keys).cumcount()
    usual = total_before / number_before.replace(0, np.nan)
    return (values / usual).fillna(1.0).replace([np.inf, -np.inf], 1.0).to_numpy()


def add_ieee_features(df):
    t = _seconds(df["event_time"])
    df["card_count_24h"] = count_in_window(df["card_key"], t, DAY)
    df["amount_vs_card_usual"] = earlier_average_ratio(df["card_key"], df["amount"])
    df["is_credit"] = (df["card6"] == "credit").astype(int)
    df["is_mobile"] = (df["DeviceType"] == "mobile").astype(int)
    df["free_email"] = df["P_emaildomain"].isin(["gmail.com", "yahoo.com", "hotmail.com", "outlook.com"]).astype(int)
    df["product_code"] = df["ProductCD"].map(lambda c: "WHCSR".find(c) if isinstance(c, str) else -1)
    return df


def add_transfer_features(df):
    t = _seconds(df["event_time"])
    df["amount_vs_usual"] = earlier_average_ratio(df["sender_id"], df["amount"])
    df["is_new_payee"] = (df.groupby(["sender_id", "payee_id"]).cumcount() == 0).astype(int)
    first_seen = df.groupby("payee_id")["event_time"].transform("min")
    df["payee_age_days"] = (df["event_time"] - first_seen).dt.total_seconds() / DAY
    df["payee_senders_7d"] = distinct_in_window(df["payee_id"], df["sender_id"], t, 7 * DAY)
    df["payee_received_7d"] = sum_in_window(df["payee_id"], t, df["amount"], 7 * DAY)
    df["sender_count_24h"] = count_in_window(df["sender_id"], t, DAY)
    return df
