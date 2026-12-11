from minisweagent.evolver.stage_screen import select


def test_ranked_diagnoses_map_to_model_boundaries_and_retain_graph_evidence() -> None:
    steps = [{"step_id": 1, "model_call": 2}, {"step_id": 2, "model_call": 4}]
    diagnoses = {"suspicious_steps": [
        dict(source_step_id=2, evidence_step_ids=[2], dependency_paths=[[2]], rank=2),
        dict(source_step_id=1, evidence_step_ids=[1, 2], dependency_paths=[[1, 2]], rank=1),
    ]}
    checkpoints = [
        dict(id=f"cp-{call}", model_call_count=call, audit_cursor=call,
             can_continue_recorded_dependencies=call != 3)
        for call in range(1, 5)
    ]
    edge = dict(src=1, dst=2, kind="FILE_USE", evidence="/app/output.csv")
    results = select(steps, diagnoses, checkpoints, edges={(1, 2): [edge]})
    assert [(point["source_step_id"], point["checkpoint_id"]) for point in results] == [(1, "cp-1"), (2, "cp-2")]
    assert results[0]["dependency_paths"] == [dict(steps=[1, 2], graph_supported=True, edges=[edge])]
    assert not results[1]["dependency_paths"][0]["graph_supported"]
