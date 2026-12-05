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

    def complete(self, prompt: str) -> str:
        message = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(
            block.text for block in message.content if block.type == "text"
        )
