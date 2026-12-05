"""LLM access through the Anthropic API.

Needs ``pip install -e ".[llm]"`` and the environment variable
``ANTHROPIC_API_KEY``. Kept apart from ``llm_baseline.py`` so the
puzzle and checking logic can be tested without network access.
"""

from __future__ import annotations


class AnthropicClient:
    """Sends one prompt per request, without tools."""

    def __init__(self, model: str, max_tokens: int):
        import anthropic

        self._client = anthropic.Anthropic()
        self.model = model
        self.max_tokens = max_tokens
        # Tokens of the last request, for the cost of the comparison.
        self.last_usage: dict[str, int] = {}

    def complete(self, prompt: str) -> str:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        self.last_usage = {
            "input_tokens": message.usage.input_tokens,
            "output_tokens": message.usage.output_tokens,
        }
        return "".join(
            block.text for block in message.content if block.type == "text"
        )
