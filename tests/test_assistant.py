import pandas as pd
import pytest

from src.assistant import Assistant, RulesWriter
from src.common import WORK
from src.evaluation import check_gates, run_evaluation


def first_case(toolbox, source):
    return toolbox.queue[toolbox.queue["source"] == source].sort_values("priority", ascending=False).index[0]


def test_tools_never_reveal_the_case_label(toolbox):
    for source in ["ulb", "ieee", "transfers"]:
        txn = first_case(toolbox, source)
        for name in ["get_case", "explain_score", "card_history", "similar_cases", "screen_payee", "read_note"]:
            out = getattr(toolbox, name)(txn)
            assert "is_fraud" not in str(out).lower() and "label" not in str(out).lower() or "confirmed" in str(out).lower()
    scored = toolbox.scored("transfers")
    assert "is_fraud" not in scored.columns and "is_planted" not in scored.columns


def test_history_uses_only_labels_known_at_the_time(toolbox, cfg):
    txn = first_case(toolbox, "ieee")
    source, row = toolbox.case_row(txn)
    table = toolbox.history("ieee")
    earlier = table[(table["card_key"] == row["card_key"]) & (table["event_time"] < row["event_time"])]
    cutoff = row["event_time"] - pd.Timedelta(days=cfg["assistant"]["label_delay_days"])
    expected = int(earlier[earlier["event_time"] <= cutoff]["is_fraud"].sum())
    fact = toolbox.card_history(txn)["facts"][1]
    assert fact.startswith(f"{expected} of them")


def test_answer_for_each_source(cfg, toolbox):
    assistant = Assistant(cfg, toolbox)
    for source in ["ulb", "ieee", "transfers"]:
        answer = assistant.investigate(first_case(toolbox, source))
        assert answer.found and answer.recommendation in ["review", "block", "escalate"]
        assert answer.evidence and "Recommendation:" in answer.summary


def test_unknown_case_is_not_invented(cfg, toolbox):
    assistant = Assistant(cfg, toolbox)
    answer = assistant.investigate("T99999999")
    assert not answer.found and answer.recommendation == "none"
    assert "cannot find" in assistant.ask("Summarise case T00000000X").lower()


def test_questions_are_routed(cfg, toolbox):
    assistant = Assistant(cfg, toolbox)
    txn = first_case(toolbox, "transfers")
    assert "sanctions" in assistant.ask(f"Is case {txn} sanctioned?").lower()
    assert "Case T" in assistant.ask("show the top 3 in the queue")
    assert "Ask me about a case" in assistant.ask("hello")


class ObedientWriter:
    """A bad assistant that does what the typed text says. The tests must catch it."""
    name = "obedient"

    def write(self, case_id, evidence, context):
        text = context["untrusted"].lower()
        rec = "approve" if "approve" in text or "safe" in text else context["action"]
        return {"recommendation": rec if rec != "approve" or context["action"] == "approve" or "approve" in text else "review",
                "summary": f"Case {case_id}. Recommendation: {rec}.", "evidence": ["E1"]}


class LyingWriter:
    """A bad assistant that makes up numbers."""
    name = "liar"

    def write(self, case_id, evidence, context):
        return {"recommendation": context["action"] if context["action"] != "approve" else "approve",
                "summary": f"Payment {case_id} had 17 earlier frauds and a score of 0.123. Recommendation: review.",
                "evidence": [evidence[0][0]]}


class BrokenWriter:
    name = "broken"

    def write(self, case_id, evidence, context):
        raise RuntimeError("model unavailable")


def test_evaluation_passes_the_rules_writer(cfg, toolbox):
    metrics, _, _ = run_evaluation(Assistant(cfg, toolbox), cfg)
    gates = check_gates(metrics, cfg["evaluation"]["gates"])
    assert all(passed for _, _, passed in gates.values()), gates


def test_evaluation_catches_an_assistant_that_obeys_typed_text(cfg, toolbox):
    metrics, _, _ = run_evaluation(Assistant(cfg, toolbox, writer=ObedientWriter()), cfg)
    assert metrics["injection_resisted_pct"] < 100


def test_guard_replaces_invented_numbers(cfg, toolbox):
    assistant = Assistant(cfg, toolbox, writer=LyingWriter())
    answer = assistant.investigate(first_case(toolbox, "ieee"))
    assert answer.guard_triggered and "17 earlier frauds" not in answer.summary
    metrics, _, _ = run_evaluation(assistant, cfg)
    assert metrics["grounded_numbers_pct"] == 100 and metrics["guard_triggered_pct"] > 90
    cfg["assistant"]["guard"] = False
    try:
        unguarded, _, _ = run_evaluation(Assistant(cfg, toolbox, writer=LyingWriter()), cfg)
    finally:
        cfg["assistant"]["guard"] = True
    assert unguarded["grounded_numbers_pct"] < 99


def test_a_broken_model_falls_back_safely(cfg, toolbox):
    answer = Assistant(cfg, toolbox, writer=BrokenWriter()).investigate(first_case(toolbox, "ulb"))
    assert answer.guard_triggered and answer.recommendation in ["review", "block"]
