from agent_trajectory_analyzer.diagnose import diagnose_anchors
from agent_trajectory_analyzer.schemas import Anchor, Edge, Graph, Segment, Step


def test_command_error_stays_at_failing_step():
    steps = [Step(i, i, "", [], [], step_summary="") for i in range(1, 4)]
    graph = Graph([{"id": i} for i in range(1, 4)], [Edge(1, 2, "FILE_USE", "x", "test"), Edge(2, 3, "FILE_USE", "x", "test")])
    anchors = [Anchor("a", 3, "command_error", [3], "x")]
    report = diagnose_anchors("", steps, [Segment(1, 3, "")], graph, anchors)
    assert report["suspicious_steps"][0]["source_step_id"] == 3
    assert all(x["source_step_id"] <= 3 for x in report["suspicious_steps"])


def test_semantic_anchor_uses_reverse_path():
    steps = [Step(i, i, "", [], [], step_summary="") for i in range(1, 4)]
    graph = Graph([{"id": i} for i in range(1, 4)], [Edge(1, 2, "FILE_USE", "x", "test"), Edge(2, 3, "FILE_USE", "x", "test")])
    anchors = [Anchor("a", 3, "decision_inconsistency", [2, 3], "x")]
    report = diagnose_anchors("", steps, [Segment(1, 3, "")], graph, anchors)
    assert any(x["source_step_id"] in (1, 2) for x in report["suspicious_steps"])


def test_fallback_reasons_are_candidate_specific():
    steps = [Step(i, i, "", [], [], step_summary="") for i in range(1, 3)]
    graph = Graph([{"id": 1}, {"id": 2}], [Edge(1, 2, "OUTPUT_USE", "comparison used", "test")])
    anchors = [Anchor("a", 2, "questionable_assumption", [1, 2], "fixed blend lacks calibration")]
    report = diagnose_anchors("", steps, [Segment(1, 2, "")], graph, anchors)
    reasons = [x["reason"] for x in report["suspicious_steps"]]
    assert len(set(reasons)) == len(reasons)
    assert any("OUTPUT_USE" in reason for reason in reasons)

