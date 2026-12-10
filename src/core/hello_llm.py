"""Phase 0 checkpoint: prove the whole chain works (config -> .env key -> LLM -> reply).

Run from the project root:  python -m src.core.hello_llm
"""

from src.core.llm import get_llm


def main() -> None:
    llm = get_llm()
    reply = llm.invoke("Say hello in one short sentence and say you are ready to teach finance.")
    print(reply.content)


if __name__ == "__main__":
    main()
