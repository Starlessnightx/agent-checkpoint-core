from agent_trajectory_analyzer.schemas import Graph, Segment, Step
from agent_trajectory_analyzer.screen import screen_trajectory


class StageLLM:
    enabled = True
    max_calls = 3

    def __init__(self):
        self.usage = {"llm_calls": 0}

    def complete_json(self, system, user):
        self.usage["llm_calls"] += 1
        return {"stages": [{"segment_id": 1, "core_decision": "QC", "evidence_step_ids": [1]},
                           {"segment_id": 2, "core_decision": "Normalization", "evidence_step_ids": [2]}], "anchors": []}


def test_stage_screen_batches_two_and_reserves_diagnose():
    steps = [Step(i, i, "", [], [], step_summary="s") for i in range(1, 6)]
    segments = [Segment(i, i, "g") for i in range(1, 6)]
    llm = StageLLM()
    screen_trajectory("task", steps, segments, Graph([{"id": i} for i in range(1, 6)], []), llm)
    assert llm.usage["llm_calls"] == 2
    assert segments[0].core_decision == "QC"
    assert segments[1].core_decision == "Normalization"
    assert segments[4].screen_status == "not_scanned_budget"
    assert segments[4].core_decision


class FailingLLM(StageLLM):
    max_calls = 2
    def complete_json(self, system, user):
        self.usage["llm_calls"] += 1
        raise RuntimeError("gateway down")


def test_failed_stage_scan_keeps_explicit_rule_fallback():
    steps = [Step(1, 1, "", [], [], step_summary="inspect metadata and QC"),
             Step(2, 2, "", [], [], step_summary="calculate spikein exposure normalization")]
    segments = [Segment(1, 2, "g")]
    screen_trajectory("task", steps, segments, Graph([{"id": 1}, {"id": 2}], []), FailingLLM())
    assert segments[0].core_decision in ("QC", "Normalization")
    assert segments[0].screen_status == "fallback_rule_after_scan_failure"
