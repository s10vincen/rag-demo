from openai import OpenAI


class OpenAICompatibleGenerator:
    """LLM adapter for OpenAI and OpenAI-compatible chat completion APIs."""

    def __init__(self, api_key: str, model: str, base_url: str | None = None) -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for answer generation")
        self.client = OpenAI(api_key=api_key, base_url=base_url or None)
        self.model = model

    def generate(self, prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return response.choices[0].message.content or ""
