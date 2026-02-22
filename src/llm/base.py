"""LLMクライアントの抽象基底。実装の差し替えが可能。"""
from abc import ABC, abstractmethod


class LLMClient(ABC):
    """ローカル/リモートLLMとのやり取りを行う抽象インターフェース。"""

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """プロンプトを送り、テキストを1件返す。"""
        pass
