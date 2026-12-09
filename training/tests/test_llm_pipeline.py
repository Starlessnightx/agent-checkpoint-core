from agent_trajectory_analyzer.diagnose import diagnose_anchors
from agent_trajectory_analyzer.schemas import Graph, Segment, Step, ToolCall
from agent_trajectory_analyzer.screen import screen_trajectory


class FakeLLM:
    enabled = True
    max_calls = 6

    def __init__(self):
        self.calls = 0
        self.usage = {"llm_calls": 0}

    def complete_json(self, system, user):
        self.calls += 1
        self.usage["llm_calls"] += 1
        if "trajectory screener" in system:
            return {"stages": [{"segment_id": 1, "core_decision": "Statistical Modeling", "evidence_step_ids": [2, 3]}],
                    "anchors": [{"step_id": 3, "signal": "decision_inconsistency", "evidence": "earlier and final decisions differ", "supporting_steps": [2, 3], "confidence": "medium"}]}
        return {"sources": [{"step_id": 2, "anchor_step_ids": [3], "reason": "decision first appears here", "evidence_step_ids": [2, 3], "status": "hypothesis"}], "unresolved_anchor_ids": []}


def test_semantic_screen_and_diagnose_really_call_llm():
    steps = [Step(i, i, "", [ToolCall(str(i), "bash", "echo ok")], [], step_summary="step {}".format(i)) for i in range(1, 4)]
    segments = [Segment(1, 3, "review")]
    graph = Graph([{"id": i} for i in range(1, 4)], [])
    llm = FakeLLM()
    anchors = screen_trajectory("task", steps, segments, graph, llm)
    report = diagnose_anchors("task", steps, segments, graph, anchors, llm)
    assert llm.calls == 2
    assert segments[0].core_decision == "Statistical Modeling"
    assert segments[0].screen_status == "screened"
    assert anchors[0].anchor_step_id == 3
    assert report["suspicious_steps"][0]["source_step_id"] == 2
