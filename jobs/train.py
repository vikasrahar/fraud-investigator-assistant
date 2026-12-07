"""Trains six models for each source, picks the best on validation data, and tests it once."""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from src.common import SOURCES, WORK, config, write_status
from src.decisions import best_thresholds, decide, total_cost
from src.models import best_f1_threshold, build_models, fit_model, torch_available
from src.sources import FEATURES


def split(data, cfg):
    first = int(len(data) * cfg["model"]["train_share"])
    second = int(len(data) * (cfg["model"]["train_share"] + cfg["model"]["validation_share"]))
    return data.iloc[:first], data.iloc[first:second], data.iloc[second:]


def run_source(source, cfg):
    data = pd.read_parquet(WORK / f"{source}.parquet").sort_values(["event_time", "txn_id"]).reset_index(drop=True)
    features = FEATURES[source]
    train, valid, test = split(data, cfg)
    for part, name in [(train, "training"), (valid, "validation"), (test, "test")]:
        if part["is_fraud"].nunique() < 2:
            raise SystemExit(f"{source}: the {name} period needs both fraud and honest payments")
    X = {name: part[features].astype(float).fillna(-1).to_numpy()
         for name, part in [("train", train), ("valid", valid), ("test", test)]}

    rows, scores = [], {}
    for name, model in build_models(cfg).items():
        fit_model(name, model, X["train"], train["is_fraud"].to_numpy(), X["valid"], valid["is_fraud"].to_numpy())
        valid_scores = model.predict_proba(X["valid"])[:, 1]
        test_scores = model.predict_proba(X["test"])[:, 1]
        line = best_f1_threshold(valid["is_fraud"], valid_scores)
        flagged = (test_scores >= line).astype(int)
        scores[name] = (valid_scores, test_scores)
        rows.append({"source": source, "model": name,
                     "validation_pr_auc": float(average_precision_score(valid["is_fraud"], valid_scores)),
                     "test_pr_auc": float(average_precision_score(test["is_fraud"], test_scores)),
                     "test_roc_auc": float(roc_auc_score(test["is_fraud"], test_scores)),
                     "test_precision": float(precision_score(test["is_fraud"], flagged, zero_division=0)),
                     "test_recall": float(recall_score(test["is_fraud"], flagged, zero_division=0))})
        print(f"  {source}: {name} validation PR-AUC {rows[-1]['validation_pr_auc']:.3f}", flush=True)

    winner = max(rows, key=lambda row: row["validation_pr_auc"])["model"]
    for row in rows:
        row["chosen"] = int(row["model"] == winner)

    # Money-based decisions, with the lines picked on validation data only
    costs = cfg["decisions"]
    valid_scores, test_scores = scores[winner]
    review_at, block_at = best_thresholds(valid_scores, valid["is_fraud"], valid["amount"], costs)
    max_reviews = int(len(test) * costs["max_review_share"])
    actions = decide(test_scores, test["amount"], review_at, block_at, max_reviews)
    nothing = np.full(len(test), "approve", dtype=object)
    flagged = (actions != "approve").astype(int)
    summary = {"source": source, "model": winner, "review_at": review_at, "block_at": block_at,
               "test_payments": len(test), "test_fraud": int(test["is_fraud"].sum()),
               "blocked": int((actions == "block").sum()), "reviewed": int((actions == "review").sum()),
               "precision": float(precision_score(test["is_fraud"], flagged, zero_division=0)),
               "recall": float(recall_score(test["is_fraud"], flagged, zero_division=0)),
               "cost_with_model": total_cost(actions, test["is_fraud"].to_numpy(), test["amount"].to_numpy(), costs),
               "cost_without_model": total_cost(nothing, test["is_fraud"].to_numpy(), test["amount"].to_numpy(), costs)}

    # Save what later steps need. Labels are kept in a separate file on purpose.
    scored = test.drop(columns=["is_fraud", "is_planted", "note_injected"]).copy()
    scored["score"], scored["action"], scored["model"] = test_scores, actions, winner
    scored.to_parquet(WORK / f"{source}_scored.parquet", index=False)
    test[["txn_id", "is_fraud", "is_planted", "note_injected"]].to_parquet(WORK / f"{source}_labels.parquet", index=False)
    train.to_parquet(WORK / f"{source}_train.parquet", index=False)
    legit = train[train["is_fraud"] == 0][features].astype(float)
    baseline = {c: {"median": float(legit[c].median()), "mean": float(legit[c].mean()),
                    "std": float(legit[c].std() or 1.0)} for c in features}
    (WORK / f"{source}_baseline.json").write_text(json.dumps(baseline))
    return rows, summary


def main():
    cfg = config()
    if not torch_available():
        print("PyTorch is not installed, so the neural network will be skipped.")
    results, summaries = [], []
    for source in SOURCES:
        if not (WORK / f"{source}.parquet").exists():
            continue
        print(f"Training on {source}", flush=True)
        rows, summary = run_source(source, cfg)
        results += rows
        summaries.append(summary)
    pd.DataFrame(results).to_csv(WORK / "model_results.csv", index=False)
    (WORK / "decision_summary.json").write_text(json.dumps(summaries, indent=1))
    write_status("train", f"{len(results)} model results for {len(summaries)} sources")


if __name__ == "__main__":
    main()
