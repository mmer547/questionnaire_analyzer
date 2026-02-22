"""OpenAI API互換のローカルLLMクライアント。"""
from .base import LLMClient


class OpenAIClient(LLMClient):
    """
    OpenAI API形式（/v1/chat/completions）でローカルLLMと通信する実装。
    Ollama（--api-base http://localhost:11434/v1）や LiteLLM / LocalAI などに対応。
    """

    def __init__(
        self,
        model: str = "gemma3:27b",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "ollama",
        timeout: float = 120.0,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def generate(self, prompt: str, **kwargs) -> str:
        from openai import OpenAI

        client = OpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
            timeout=self.timeout,
        )
        messages = [{"role": "user", "content": prompt}]
        extra = {k: v for k, v in kwargs.items() if k in ("temperature", "max_tokens")}
        resp = client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=False,
            **extra,
        )
        content = resp.choices[0].message.content if resp.choices else ""
        return (content or "").strip()
