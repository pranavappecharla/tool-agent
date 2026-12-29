import pytest

from agent import tools


@pytest.mark.parametrize("expr, expected", [
    ("2 + 3 * 4", 14),
    ("(10 - 4) / 3", 2),
    ("2 ** 10", 1024),
    ("-5 + 2", -3),
])
def test_calculator(expr, expected):
    assert tools.calculator(expr)["result"] == expected


@pytest.mark.parametrize("expr", ["__import__('os')", "1 / 0", "2 ** 1000", "abc"])
def test_calculator_rejects_bad_input(expr):
    assert "error" in tools.calculator(expr)


def test_notes_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "NOTES_FILE", str(tmp_path / "notes.json"))
    assert tools.list_notes() == {"notes": []}
    tools.add_note("buy creatine")
    tools.add_note("study for CICS 160")
    texts = [n["text"] for n in tools.list_notes()["notes"]]
    assert texts == ["buy creatine", "study for CICS 160"]


def test_current_time_bad_timezone():
    assert "error" in tools.current_time("Mars/Olympus")


def test_unknown_tool():
    assert "error" in tools.run_tool("does_not_exist", {})


def test_bad_arguments():
    assert "error" in tools.run_tool("calculator", {"wrong": 1})


def test_every_tool_has_a_schema():
    for name, (fn, schema) in tools.TOOLS.items():
        assert schema["function"]["name"] == name
        assert callable(fn)
