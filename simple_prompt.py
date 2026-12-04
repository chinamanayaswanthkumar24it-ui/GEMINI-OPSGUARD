"""Minimal OpsGuard smoke test using the Google GenAI SDK."""

import sys

from gemini_utils import build_client, ask_gemini, read_api_key


def main() -> None:
    """Generate and print one concise explanation."""
    api_key = read_api_key()
    with build_client(api_key) as client:
        answer = ask_gemini(client, "Hello Gemini! Explain AI in simple words.")

    print(answer)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
