"""Thin OpenAI-compatible client wrapper for the local Gemma server."""

import os

from dotenv import load_dotenv
from openai import OpenAI

# Load optional overrides from a .env file in the project root.
load_dotenv()

BASE_URL = os.getenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1")
MODEL = os.getenv("LLM_MODEL", "gemma-4-E2B-it-UD-Q4_K_XL")
# llama-server doesn't require a real key, but the OpenAI SDK expects a non-empty string.
API_KEY = os.getenv("LLM_API_KEY", "local")

client = OpenAI(base_url=BASE_URL, api_key=API_KEY, timeout=120.0)


def ask_llm(
    prompt: str,
    system_prompt: str = "You are a helpful assistant.",
    temperature: float = 0.0,
    max_tokens: int | None = 512,
    enable_thinking: bool = False,
    stream: bool = False,
) -> str:
    """Send a single-turn chat completion request and return the text response.

    gemma-4-E2B on llama-server emits hidden `reasoning_content` tokens by default,
    which can exhaust `max_tokens` before outputting `content` and slows down local
    RAG; disabling thinking by default keeps responses fast and predictable.

    When stream=True, tokens are printed to stdout as they arrive while also
    returning the full assembled response string.
    """
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ]
    extra_body = {"chat_template_kwargs": {"enable_thinking": enable_thinking}}

    if not stream:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        return (response.choices[0].message.content or "").strip()

    parts: list[str] = []
    events = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        extra_body=extra_body,
        stream=True,
    )
    for chunk in events:
        if chunk.choices and chunk.choices[0].delta.content:
            delta = chunk.choices[0].delta.content
            print(delta, end="", flush=True)
            parts.append(delta)
    print()
    return "".join(parts).strip()


if __name__ == "__main__":
    print(f"Using model '{MODEL}' at {BASE_URL}\n")

    print("=== 1. Sanity check ===")
    ask_llm("In one sentence, what is Reciprocal Rank Fusion?", stream=True)

    print("\n=== 2. Domain baseline (no RAG) ===")
    ask_llm(
        "According to the GitLab Handbook, what are the confidentiality levels "
        "and what is the Slack message retention policy?",
        stream=True,
    )
