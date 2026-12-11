import json

from src.workflow import chat
from src.workflow.synthesizer import FinalAnswer


class FakeAssistant:
    def __init__(self, store=None):
        self.asked = []

    def ask(self, question, history):
        self.asked.append((question, list(history)))
        section = {"agent": "finance_qa", "label": "Finance Q&A", "text": "An answer.", "sources": [],
                   "grounded": True, "status": "ok"}
        return FinalAnswer(sections=[section], routed_to=["finance_qa"])


def run(monkeypatch, capsys, inputs, argv=None):
    fake = FakeAssistant()
    monkeypatch.setattr(chat, "build_assistant", lambda portfolio_store=None: fake)
    lines = iter(inputs)
    monkeypatch.setattr("builtins.input", lambda prompt="": next(lines))
    code = chat.main(argv or [])
    return code, fake, capsys.readouterr().out


def test_asks_then_quits_and_remembers_history(monkeypatch, capsys):
    code, fake, out = run(monkeypatch, capsys, ["What is an ETF?", "", "and a fund?", "quit"])
    assert code == 0 and [q for q, _ in fake.asked] == ["What is an ETF?", "and a fund?"]
    assert fake.asked[1][1][0] == {"role": "user", "content": "What is an ETF?"}
    assert "routed to: finance_qa" in out and "An answer." in out


def test_ctrl_d_exits_cleanly(monkeypatch, capsys):
    def eof(prompt=""):
        raise EOFError

    fake = FakeAssistant()
    monkeypatch.setattr(chat, "build_assistant", lambda portfolio_store=None: fake)
    monkeypatch.setattr("builtins.input", eof)
    assert chat.main([]) == 0


def test_portfolio_flag_loads_a_file(monkeypatch, capsys, tmp_path):
    path = tmp_path / "p.json"
    path.write_text(json.dumps([{"symbol": "AAPL", "shares": 2}]))
    code, _, out = run(monkeypatch, capsys, ["quit"], ["--portfolio", str(path)])
    assert code == 0 and "Loaded 1 holding" in out


def test_bad_portfolio_file_reports_and_stops(monkeypatch, capsys, tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("not json")
    code, _, out = run(monkeypatch, capsys, ["quit"], ["--portfolio", str(path)])
    assert code == 1 and "Could not load the portfolio" in out
