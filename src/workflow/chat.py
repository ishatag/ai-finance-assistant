"""Phase 4 checkpoint: chat with the whole workflow in the terminal.

    python -m src.workflow.chat

Type a question; type  quit  to leave. The line "[routed to: ...]" shows which agents the router
picked, which is the easiest way to see the router working.
"""

import sys

from src.workflow.assistant import build_assistant


def main() -> int:
    assistant = build_assistant()
    history: list[dict] = []
    print("AI Finance Assistant (education, not advice). Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit", "q"}:
            return 0
        if not question:
            continue
        answer = assistant.ask(question, history)
        print(f"\n[routed to: {', '.join(answer.routed_to) or 'none'}]\n")
        print(answer.render() + "\n")
        history += [{"role": "user", "content": question}, {"role": "assistant", "content": answer.text}]


if __name__ == "__main__":
    sys.exit(main())
