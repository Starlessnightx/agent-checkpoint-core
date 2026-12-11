from agent_trajectory_analyzer.schemas import Edge, Graph, Observation, Step, ToolCall
from agent_trajectory_analyzer.screen import _merge_anchors, screen_deterministic


def st(i, text, rc=0):
    return Step(i, i, "", [], [Observation(str(i), rc, text, text, i)], step_summary="")


def test_validation_discrepancy_and_empty():
    anchors = screen_deterministic([st(1, "all structures pass validation"), st(2, "trial-4 negative clearance = -0.2")])
    a = next(x for x in anchors if x.signal == "validation_discrepancy")
    assert a.evidence_step_ids == [1, 2]
    assert screen_deterministic([st(1, "ok")]) == []


def test_recovery_status_comes_from_graph():
    anchors = screen_deterministic([st(1, "Traceback", 1)])
    graph = Graph([{"id": 1}, {"id": 2}], [Edge(1, 2, "ERROR_RECOVERY", "retry succeeded", "test")])
    merged = _merge_anchors(anchors, graph, 12)
    assert merged[0].status == "recovered"


def test_fixed_blend_and_classification_escalation():
    prior = Step(1, 1, "high-grade tear with residual fibers", [], [], step_summary="")
    blend = Step(2, 2, "", [ToolCall("2", "bash", "effect=0.35*np.array(robust)+0.65*np.median(L,axis=1)")], [], step_summary="")
    final = Step(3, 3, "", [ToolCall("3", "bash", "finding_type='full_thickness_tear'")], [], step_summary="")
    anchors = screen_deterministic([prior, blend, final])
    assert any(a.anchor_step_id == 2 and a.signal == "questionable_assumption" for a in anchors)
    assert any(a.anchor_step_id == 3 and a.signal == "decision_inconsistency" for a in anchors)

