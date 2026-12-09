"""Ask the assistant from the command line (live demo of answer(question)).

    uv run python -m scripts.ask                        # the 5 sample questions from the brief
    uv run python -m scripts.ask "Does ZenTunnel work on Linux?"
    uv run python -m scripts.ask --stream "ZenTunnel shows error ZT-401. What should I do?"

Prints each result as the JSON contract {"answer", "citations", "abstained"}. With --stream
the answer text appears as it is generated, followed by the validated result.
Needs the ingested database and the configured model providers (.env).
"""

import argparse
import json
import sys

from app.answer import answer, get_pipeline
from app.core.logging import configure_logging
from app.generation.generator import AnswerDelta
from app.rag.pipeline import InvalidQuestionError

SAMPLE_QUESTIONS = [
    "My account got locked. How long until it unlocks by itself?",
    "What VPN server address should I use when working from home?",
    "What is the resolution target for a P2 ticket?",
    "How do I get a parking pass for the Gurugram office?",
    "Hi, I'm Anand Sharma (anand.sharma@vectralogistics.example, +91 9876543210). "
    "Company mail doesn't show up in my iPhone's built-in Mail app. How do I fix it?",
]


def ask_streaming(question: str) -> dict:
    for event in get_pipeline().stream(question):
        if isinstance(event, AnswerDelta):
            print(event.text, end="", flush=True)
            continue
        if event.replaces_stream:
            print("\n[the text above was withdrawn and replaced by the answer below]", end="")
        print()
        return event.answer.model_dump()
    raise RuntimeError("stream ended without a final answer")  # never happens: AnswerDone is always last


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("questions", nargs="*", help="questions to ask (default: the brief's 5 samples)")
    parser.add_argument("--stream", action="store_true", help="show the answer as it is generated")
    args = parser.parse_args()
    configure_logging("WARNING")

    for question in args.questions or SAMPLE_QUESTIONS:
        print(f"\nQ: {question}")
        try:
            result = ask_streaming(question) if args.stream else answer(question)
        except InvalidQuestionError as exc:
            print(f"Invalid question: {exc}", file=sys.stderr)
            sys.exit(2)
        print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
