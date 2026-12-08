"""Activity: structured output into a Pydantic model (ExtractedInvoice), then one tool
(get_exchange_rate) with the full tool-call round trip. Official OpenAI SDK -> Gemini.

Run: uv run python activities/day11/invoice_tool.py
"""

import json
from datetime import date

from openai import OpenAI
from pydantic import BaseModel, Field

from ai_lab.config import get_settings

settings = get_settings()
client = OpenAI(
    api_key=settings.llm_api_key.get_secret_value(),
    base_url=settings.llm_base_url + "/",
    timeout=settings.request_timeout_s,
    max_retries=settings.max_retries,
)
MODEL = settings.llm_model


class LineItem(BaseModel):
    description: str
    quantity: int = Field(ge=1)
    unit_price: float = Field(ge=0)


class ExtractedInvoice(BaseModel):
    invoice_number: str
    vendor: str
    invoice_date: date
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO 4217 code, e.g. USD")
    items: list[LineItem]
    total: float = Field(ge=0)


INVOICE_TEXT = """INVOICE #INV-2026-0412   Date: 28 Nov 2026
From: NetCore Supplies GmbH, Berlin
2 x Wi-Fi access point @ 149.00
1 x Network switch 24-port @ 310.50
Total due: EUR 608.50"""

# 1) Structured output: the SDK sends the JSON schema and parses the reply into the model.
completion = client.beta.chat.completions.parse(
    model=MODEL,
    messages=[
        {"role": "system", "content": "Extract the invoice fields exactly as written."},
        {"role": "user", "content": INVOICE_TEXT},
    ],
    response_format=ExtractedInvoice,
    temperature=0,
)
invoice = completion.choices[0].message.parsed
print("Extracted:", invoice.model_dump_json(indent=1))
assert abs(sum(i.quantity * i.unit_price for i in invoice.items) - invoice.total) < 0.01

# 2) Tool calling: the model asks for get_exchange_rate, we run it, send the result back.
RATES_TO_INR = {"EUR": 98.40, "USD": 88.90, "GBP": 112.30}  # fixed demo rates, not live data


def get_exchange_rate(currency: str) -> dict:
    rate = RATES_TO_INR.get(currency.upper())
    return (
        {"currency": currency.upper(), "to": "INR", "rate": rate} if rate else {"error": "unknown"}
    )


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_exchange_rate",
            "description": "Exchange rate from a currency to Indian rupees (INR).",
            "parameters": {
                "type": "object",
                "properties": {"currency": {"type": "string", "description": "ISO code, e.g. EUR"}},
                "required": ["currency"],
            },
        },
    }
]
messages = [
    {"role": "system", "content": "Use the tool for exchange rates. Never guess a rate."},
    {
        "role": "user",
        "content": f"What is this invoice's total in INR? {invoice.model_dump_json()}",
    },
]
for _ in range(3):  # model -> tool -> model, at most 3 rounds
    reply = (
        client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOLS, tool_choice="auto", temperature=0
        )
        .choices[0]
        .message
    )
    if not reply.tool_calls:
        print("Answer:", reply.content.strip())
        break
    messages.append(reply.model_dump(exclude_none=True))
    for call in reply.tool_calls:
        args = json.loads(call.function.arguments)
        result = get_exchange_rate(**args)
        print(f"Tool call: {call.function.name}({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(result)})
print(f"Check: 608.50 x 98.40 = {608.50 * 98.40:,.2f} INR")
