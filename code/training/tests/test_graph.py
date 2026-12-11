from agent_trajectory_analyzer.graph_builder import build_dependency_graph
from agent_trajectory_analyzer.schemas import Observation, Step, ToolCall


def step(i, reads=(), writes=(), execs=(), tags=(), command=""):
    return Step(i, i, "", [ToolCall(str(i), "bash", command)], [], list(reads), list(writes), list(execs), [], list(tags), "")


def test_last_writer_and_unrelated_file():
    graph = build_dependency_graph([step(1, writes=["a.py"]), step(2, writes=["a.py"]), step(3, execs=["a.py"]), step(4, reads=["b.py"])])
    triples = {(e.src, e.dst, e.kind) for e in graph.edges}
    assert (1, 2, "FILE_MODIFY") in triples
    assert (2, 3, "FILE_USE") in triples
    assert not any(e.dst == 4 for e in graph.edges)
    assert all(e.src < e.dst and e.evidence for e in graph.edges)


def test_targeted_recovery_only():
    graph = build_dependency_graph([
        step(1, execs=["dock.py"], tags=["missing_module"], command="python dock.py"),
        step(2, command="echo unrelated"),
        step(3, execs=["dock.py"], command="PYTHONPATH=. python dock.py"),
    ])
    assert any(e.src == 1 and e.dst == 3 and e.kind == "ERROR_RECOVERY" for e in graph.edges)
    assert not any(e.dst == 2 for e in graph.edges)


def test_explicit_output_reuse_only():
    a = step(1, command="make")
    a.observations = [Observation("1", 0, "/tmp/result-123456789.pkl", "/tmp/result-123456789.pkl", 2)]
    b = step(2, command="python check.py /tmp/result-123456789.pkl")
    c = step(3, command="echo unrelated")
    graph = build_dependency_graph([a, b, c])
    assert any(e.src == 1 and e.dst == 2 and e.kind == "OUTPUT_USE" for e in graph.edges)
    assert not any(e.src == 1 and e.dst == 3 and e.kind == "OUTPUT_USE" for e in graph.edges)


def test_comparison_output_to_adjacent_decision():
    a = step(1, command="compare")
    a.observations = [Observation("1", 0, "median diff vs robust 0.12", "median diff vs robust 0.12", 2)]
    b = step(2, command="replace effect with median robust blend")
    b.assistant_text = "I will use the median and robust estimate"
    graph = build_dependency_graph([a, b])
    edge = next(e for e in graph.edges if e.src == 1 and e.dst == 2 and e.kind == "OUTPUT_USE")
    assert "comparative output" in edge.evidence

