"""Minimal OpsGuard smoke test using LangChain + Gemini."""

import sys

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from gemini_utils import GEMINI_MODEL, read_api_key


def main() -> None:
    """Send one bounded request through LangChain and print its answer."""
    api_key = read_api_key(prompt_if_missing=True)
    llm = ChatGoogleGenerativeAI(
        model=GEMINI_MODEL,
        api_key=api_key,
        temperature=0.1,
        max_output_tokens=200,
        request_timeout=30,
        max_retries=3,
    )

    try:
        response = llm.invoke(
            "Explain Navy Day celebrations in Visakhapatnam in two sentences."
        )
    except ChatGoogleGenerativeAIError as exc:
        raise RuntimeError(
            "Gemini could not complete the request. Check API access, quota, and model availability."
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            "The Gemini request could not reach the service. Check the network connection."
        ) from exc

    if not isinstance(response.content, str) or not response.content.strip():
        raise RuntimeError("Gemini returned no usable text for this request.")

    print("Answer:", response.content.strip())
    print("Token usage:", response.usage_metadata or "not reported")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
