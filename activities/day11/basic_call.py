"""Activity: one prompt with a system message using the official OpenAI Python SDK
(pointed at Gemini's OpenAI-compatible API); print text + token usage at temperature 0 and 1.

Run: uv run python activities/day11/basic_call.py
"""

from openai import OpenAI

from ai_lab.config import get_settings

settings = get_settings()
client = OpenAI(
    api_key=settings.llm_api_key.get_secret_value(),
    base_url=settings.llm_base_url + "/",
    timeout=settings.request_timeout_s,
    max_retries=settings.max_retries,
)

SYSTEM = "You are a helpdesk assistant. Answer in one short sentence."
USER = "Suggest a name for an internal IT support chatbot."

for temperature in (0.0, 0.0, 1.0, 1.0):  # each twice: does the answer change between runs?
    resp = client.chat.completions.create(
        model=settings.llm_model,
        messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}],
        temperature=temperature,
    )
    u = resp.usage
    print(f"temperature {temperature}: {resp.choices[0].message.content.strip()!r}")
    out = u.total_tokens - u.prompt_tokens  # includes any thinking tokens
    print(f"   tokens: input {u.prompt_tokens}, output {out}, total {u.total_tokens}")
