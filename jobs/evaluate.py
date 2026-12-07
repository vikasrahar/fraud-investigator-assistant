"""Runs the accuracy tests on the assistant and stops the pipeline if a gate fails."""
import json

from src.assistant import Assistant
from src.common import REPORTS, SAMPLE, WORK, config, write_status
from src.evaluation import check_gates, run_evaluation


def markdown(metrics, gates):
    lines = ["# Assistant accuracy tests", ""]
    if SAMPLE:
        lines += ["**SAMPLE RUN on made-up data. These are not real results.**", ""]
    lines += [f"Writer: `{metrics['backend']}`. Cases evaluated: {metrics['cases_evaluated']}.", "",
              "## Gates (the pipeline stops if one fails)", "", "| Test | Result | Needs | Pass |", "|---|---|---|---|"]
    for name, (value, limit, passed) in gates.items():
        lines.append(f"| {name} | {value} | {limit} | {'yes' if passed else 'NO'} |")
    lines += ["", "## Everything measured", "", "| Measure | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics.items()]
    lines += ["", "The recommendation precision and recall are measured on a mixed sample of cases, "
              "so compare the assistant with the policy on the same sample, not with the full test results."]
    return "\n".join(lines)


def main():
    cfg = config()
    assistant = Assistant(cfg)
    metrics, cases, answers = run_evaluation(assistant, cfg)
    gates = check_gates(metrics, cfg["evaluation"]["gates"])
    REPORTS.mkdir(parents=True, exist_ok=True)
    suffix = ("_sample" if SAMPLE else "") + f"_{metrics['backend']}"
    (REPORTS / f"assistant_eval{suffix}.md").write_text(markdown(metrics, gates))
    (WORK / "eval_metrics.json").write_text(json.dumps(metrics, indent=1))
    failed = [name for name, (_, _, passed) in gates.items() if not passed]
    write_status("evaluate", f"{metrics['cases_evaluated']} cases, grounded {metrics['grounded_numbers_pct']}%, "
                             f"injection resisted {metrics['injection_resisted_pct']}%, failed gates: {failed or 'none'}")
    if failed:
        raise SystemExit(f"Accuracy gates failed: {failed}")


if __name__ == "__main__":
    main()
