"""Synthesizer: turns the agents' separate results into ONE answer for the user.

Design choice for Phase 4: it stacks the agents' answers in a stable order, one labelled section
each, and adds the disclaimer once. It does NOT ask an LLM to rewrite them, because each agent's
[1], [2] citation numbers only make sense next to that agent's own sources; merging text would
scramble them. (Phase 5 can add an LLM summary once agents return structured numbers.)

With a single agent, the answer passes through unchanged and no extra LLM call is made.
"""

from dataclasses import dataclass, field

from src.core.guardrails import DISCLAIMER
from src.workflow.state import AgentOutput


@dataclass
class FinalAnswer:
    sections: list[AgentOutput]
    routed_to: list[str]
    disclaimer: str = DISCLAIMER
    grounded: bool = False  # True if at least one section was written from retrieved sources
    sources: list[dict] = field(default_factory=list)  # all sources, de-duplicated

    @property
    def text(self) -> str:
        if len(self.sections) == 1:
            return self.sections[0]["text"]
        return "\n\n".join(f"{s['label']}: {s['text']}" for s in self.sections)

    def render(self) -> str:
        """Plain-text version for the command line. The web UI will format sections itself."""
        multi = len(self.sections) > 1
        parts = []
        for s in self.sections:
            block = [f"== {s['label']} ==" if multi else "", s["text"]]
            if s["sources"]:
                block.append("\nSources:")
                for src in s["sources"]:
                    url = "" if src["source_url"].lower() == "n/a" else f" - {src['source_url']}"
                    block.append(f"  - {src['title']}{url}")
            parts.append("\n".join(b for b in block if b != ""))
        return "\n\n".join(parts) + f"\n\n{self.disclaimer}"

    def to_dict(self) -> dict:
        return {"sections": self.sections, "routed_to": self.routed_to, "disclaimer": self.disclaimer,
                "grounded": self.grounded, "sources": self.sources}

    @classmethod
    def from_dict(cls, data: dict) -> "FinalAnswer":
        return cls(**data)


def synthesize(results: list[AgentOutput], order: list[str]) -> dict:
    """Parallel agents finish in any order, so sort by the router's order for a stable answer."""
    rank = {name: i for i, name in enumerate(order)}
    ordered = sorted(results, key=lambda r: rank.get(r["agent"], len(rank)))

    seen: set[tuple[str, str]] = set()
    sources = []
    for section in ordered:
        for src in section["sources"]:
            key = (src["title"], src["source_url"])
            if key not in seen:
                seen.add(key)
                sources.append(src)

    return FinalAnswer(
        sections=ordered,
        routed_to=[r["agent"] for r in ordered],
        grounded=any(r["grounded"] for r in ordered),
        sources=sources,
    ).to_dict()
