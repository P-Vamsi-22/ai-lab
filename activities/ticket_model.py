"""Activity 2: validate one good and one bad support ticket with Pydantic.

Run:  uv run python activities/ticket_model.py
"""

from pydantic import ValidationError

from ai_lab.models import Ticket

good = {"id": 101, "email": "Hari@Example.com", "priority": 4, "tags": [" VPN ", "login", "vpn"]}
bad = {"id": 0, "email": "not-an-email", "priority": 9, "tags": ["needs reply"]}

ticket = Ticket.model_validate(good)
print("GOOD ->", ticket.model_dump_json())

try:
    Ticket.model_validate(bad)
except ValidationError as exc:
    print(f"BAD  -> {exc.error_count()} validation errors")
    for err in exc.errors():
        print(f"  - {'.'.join(str(p) for p in err['loc'])}: {err['msg']}")
