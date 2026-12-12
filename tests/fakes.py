"""Test doubles. Tests never call a real LLM (project rule)."""

from agent.llm import Completion, Message


class FakeLLM:
    """An LLMClient that returns scripted replies in order and records every request."""

    def __init__(
        self,
        replies: list[str],
        *,
        model: str = "fake-model",
        input_tokens: int = 100,
        output_tokens: int = 20,
    ) -> None:
        self.model = model
        self._replies = list(replies)
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self.requests: list[list[Message]] = []

    def complete(self, messages: list[Message], *, json_mode: bool = True) -> Completion:
        self.requests.append([dict(m) for m in messages])
        if not self._replies:
            raise AssertionError("FakeLLM ran out of scripted replies")
        return Completion(
            text=self._replies.pop(0),
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            model=self.model,
        )
