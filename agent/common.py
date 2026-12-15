from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()  # reads ANTHROPIC_API_KEY from .env


def get_model() -> ChatAnthropic:
    return ChatAnthropic(
        model="claude-opus-5-5",
        max_tokens=16000,
        effort="medium",  # low | medium | high | xhigh | max
        # Server-side retry on another model if the request is refused.
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )
