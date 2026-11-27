"""Shared Gemini chat model configuration."""

import os

from google.genai.errors import ServerError
from langchain_core.runnables import Runnable
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError


def get_llm(temperature: float = 0.3) -> Runnable:
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_API_KEY is missing. Add it to your .env file.")

    model = os.getenv("GEMINI_MODEL", "gemini-3.7-flash")
    fallback_model = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")

    def build(name: str, attempts: int) -> ChatGoogleGenerativeAI:
        # max_retries counts total attempts, with exponential backoff between them.
        return ChatGoogleGenerativeAI(
            model=name,
            api_key=api_key,
            temperature=temperature,
            max_retries=attempts,
        )

    if not fallback_model or fallback_model == model:
        return build(model, 6)

    # If the main model keeps returning a server error (such as 503 high demand)
    # or a 429 rate/quota limit, send the same request to the fallback model.
    return build(model, 3).with_fallbacks(
        [build(fallback_model, 6)],
        exceptions_to_handle=(ServerError, GoogleRateLimitError),
    )
