import json

import pytest
from pydantic import ValidationError

from ai_lab.models import Ticket


def test_good_ticket_is_cleaned_and_serialized():
    t = Ticket.model_validate(
        {"id": 1, "email": "a@example.com", "priority": 2, "tags": [" VPN", "vpn", "", "Login"]}
    )
    assert t.tags == ["vpn", "login"]
    assert json.loads(t.model_dump_json()) == {
        "id": 1,
        "email": "a@example.com",
        "priority": 2,
        "tags": ["vpn", "login"],
    }


@pytest.mark.parametrize(
    "field, value",
    [("id", 0), ("email", "nope"), ("priority", 6), ("priority", 0), ("tags", ["two words"])],
)
def test_bad_ticket_fields_are_rejected(field, value):
    data = {"id": 1, "email": "a@example.com", "priority": 3, "tags": []} | {field: value}
    with pytest.raises(ValidationError) as exc:
        Ticket.model_validate(data)
    assert exc.value.errors()[0]["loc"][0] == field


def test_unknown_field_is_rejected():
    with pytest.raises(ValidationError, match="Extra inputs"):
        Ticket.model_validate({"id": 1, "email": "a@example.com", "priority": 3, "owner": "x"})
