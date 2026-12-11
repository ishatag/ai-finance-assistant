"""Fixed safety text shared by every agent.

These strings are written in CODE, not left to the LLM. A model can forget to add a disclaimer;
a line of Python cannot. (Phase 7 will add input/output checks next to these.)
"""

DISCLAIMER = (
    "This is general education, not personalized financial, tax or legal advice. "
    "For decisions about your own situation, talk to a licensed professional."
)

NO_SOURCE_MESSAGE = (
    "I don't have a source in my knowledge base for that, so I won't guess. "
    "Try rephrasing, or ask about a topic like investing basics, retirement accounts, taxes, "
    "risk and diversification, or how markets work."
)

LLM_UNAVAILABLE_MESSAGE = (
    "I found relevant sources, but I couldn't reach the language model right now to write the "
    "answer. Please try again in a moment. The sources below may still help."
)
