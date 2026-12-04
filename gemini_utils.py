"""Shared Gemini configuration for OpsGuard Triage."""

from __future__ import annotations

import getpass
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

GEMINI_MODEL = "gemini-3.5-flash-lite"
TIMEOUT_MS = 30_000
RETRY_ATTEMPTS = 3


class GeminiCallError(RuntimeError):
    """Raised when a Gemini response cannot be safely used by the application."""


def read_api_key(*, prompt_if_missing: bool = False) -> str:
    """Load the API key without printing or logging its value."""
    load_dotenv(Path(__file__).with_name(".env"), override=False)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key and prompt_if_missing:
        api_key = getpass.getpass("Enter your Gemini API key (input hidden): ")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Add it to the local .env file or environment."
        )
    return api_key


def build_client(api_key: str) -> genai.Client:
    """Create a client with bounded retries and a finite request timeout."""
    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            timeout=TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=RETRY_ATTEMPTS),
        ),
    )


def ask_gemini(client: genai.Client, prompt: str) -> str:
    """Generate a non-empty text response or raise a safe, actionable error."""
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
        )
    except errors.ClientError as exc:
        raise GeminiCallError(
            f"Gemini rejected the request (HTTP {exc.code}). "
            "Check the API key, quota, and model access."
        ) from exc
    except errors.ServerError as exc:
        raise GeminiCallError(
            f"Gemini is temporarily unavailable (HTTP {exc.code}). Try again later."
        ) from exc
    except OSError as exc:
        raise GeminiCallError(
            "The Gemini request could not reach the service. Check the network connection."
        ) from exc

    text = response.text
    if not isinstance(text, str) or not text.strip():
        raise GeminiCallError("Gemini returned no usable text for this request.")
    return text.strip()
