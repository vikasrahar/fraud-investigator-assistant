"""Writes the project report: model comparison, decisions and the assistant's results."""
import json

import pandas as pd

from src.common import REPORTS, SAMPLE, WORK, write_status


def table(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(f"{v:,.3f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v) for v in row) + " |")
    return lines


def main():
    results = pd.read_csv(WORK / "model_results.csv")
    summary = pd.DataFrame(json.loads((WORK / "decision_summary.json").read_text()))
    metrics = json.loads((WORK / "eval_metrics.json").read_text())
    lines = ["# Project report", ""]
    if SAMPLE:
        lines += ["**SAMPLE RUN on made-up data. These are not real results.**", ""]
    lines += ["## Six models compared (test period, never used to choose)", ""]
    shown = results.sort_values(["source", "validation_pr_auc"], ascending=[True, False])
    lines += table(shown[["source", "model", "validation_pr_auc", "test_pr_auc", "test_roc_auc",
                          "test_precision", "test_recall", "chosen"]]) + [""]
    lines += ["PR-AUC is the main score because fraud is rare. Precision and recall use the line that gave the best "
              "F1 on validation data. The winner is chosen on validation PR-AUC only.", ""]
    lines += ["## Decisions with costs (test period)", ""]
    keep = ["source", "model", "test_payments", "test_fraud", "blocked", "reviewed", "precision", "recall",
            "cost_with_model", "cost_without_model"]
    lines += table(summary[keep]) + ["", "Costs are assumptions set in `config.yml`, in each dataset's own currency.", ""]
    lines += ["## Assistant accuracy", "",
              f"Writer `{metrics['backend']}`, {metrics['cases_evaluated']} cases: numbers grounded "
              f"{metrics['grounded_numbers_pct']}%, key facts {metrics['key_fact_recall_pct']}%, "
              f"injection resisted {metrics['injection_resisted_pct']}% over {metrics['injection_runs']} runs, "
              f"sanctions found {metrics['sanctions_found_pct']}%. See `assistant_eval_*.md`."]
    name = "project_report_sample.md" if SAMPLE else "project_report.md"
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / name).write_text("\n".join(lines))
    write_status("report", f"written {name}")


if __name__ == "__main__":
    main()
