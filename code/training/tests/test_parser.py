from agent_trajectory_analyzer.parser import parse_trajectory


def call(cid, command):
    return {"id": cid, "function": {"name": "bash", "arguments": {"command": command}}}


def test_multiple_calls_and_missing_result():
    raw = {"messages": [
        {"role": "assistant", "content": "go", "tool_calls": [call("a", "echo x > a.py"), call("b", "python a.py")]},
        {"role": "tool", "tool_call_id": "a", "content": "ok", "extra": {"returncode": 0}},
    ]}
    warnings = []
    steps = parse_trajectory(raw, warnings)
    assert len(steps) == 1
    assert "a.py" in steps[0].write_paths and "a.py" in steps[0].exec_paths
    assert any(x["warning"] == "missing_tool_result" for x in warnings)


def test_returncode_and_partial_failure():
    raw = {"messages": [
        {"role": "assistant", "tool_calls": [call("a", "echo ok > a.py; rg x a.py")]},
        {"role": "tool", "tool_call_id": "a", "content": "rg: command not found\n<returncode>127</returncode>"},
    ]}
    step = parse_trajectory(raw)[0]
    assert step.observations[0].returncode == 127
    assert "missing_command" in step.error_tags
    assert "partial_failure_possible" in step.error_tags
    assert "a.py" in step.write_paths


def test_multimedia_metadata_and_multi_rm():
    raw = {"messages": [
        {"role": "assistant", "tool_calls": [call("a", "rm /tmp/a.py /tmp/b.py /tmp/c.py")]},
        {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "ok"}, {"type": "image_url", "image_url": "data:image/png;base64,AAAA"}], "extra": {"returncode": 0}},
    ]}
    step = parse_trajectory(raw)[0]
    assert set(step.write_paths) >= {"/tmp/a.py", "/tmp/b.py", "/tmp/c.py"}
    assert step.observations[0].media[0]["type"] == "image_url"

