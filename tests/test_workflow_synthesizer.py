from src.core.guardrails import DISCLAIMER
from src.workflow.synthesizer import FinalAnswer, synthesize


def out(agent, text="t", sources=None, grounded=True, status="ok"):
    return {"agent": agent, "label": agent.upper(), "text": text, "sources": sources or [],
            "grounded": grounded, "status": status}


def src(title, url="https://x"):
    return {"title": title, "source_name": "S", "source_url": url, "category": "taxes"}


def test_single_result_passes_through_unchanged():
    final = FinalAnswer.from_dict(synthesize([out("finance_qa", "An ETF is a basket [1].", [src("ETF")])], ["finance_qa"]))
    assert final.text == "An ETF is a basket [1]."
    assert final.routed_to == ["finance_qa"] and final.grounded is True
    rendered = final.render()
    assert "==" not in rendered  # no section headings for a single answer
    assert "Sources:" in rendered and rendered.endswith(DISCLAIMER)


def test_sections_follow_router_order_not_finish_order():
    results = [out("tax_education", "tax"), out("finance_qa", "basics")]
    final = FinalAnswer.from_dict(synthesize(results, ["finance_qa", "tax_education"]))
    assert final.routed_to == ["finance_qa", "tax_education"]


def test_disclaimer_appears_once_and_sections_are_labelled():
    results = [out("finance_qa", "a", [src("A")]), out("tax_education", "b", [src("B")])]
    rendered = FinalAnswer.from_dict(synthesize(results, ["finance_qa", "tax_education"])).render()
    assert rendered.count(DISCLAIMER) == 1
    assert "== FINANCE_QA ==" in rendered and "== TAX_EDUCATION ==" in rendered


def test_sources_are_deduplicated_across_sections():
    results = [out("finance_qa", sources=[src("Same"), src("One")]), out("tax_education", sources=[src("Same")])]
    final = synthesize(results, ["finance_qa", "tax_education"])
    assert [s["title"] for s in final["sources"]] == ["Same", "One"]


def test_not_grounded_when_no_agent_used_sources():
    final = synthesize([out("portfolio_analysis", grounded=False, status="not_built")], ["portfolio_analysis"])
    assert final["grounded"] is False


def test_round_trip_dict():
    data = synthesize([out("finance_qa")], ["finance_qa"])
    assert FinalAnswer.from_dict(data).to_dict() == data
