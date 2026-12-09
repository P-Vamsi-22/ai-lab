"""Typed tools with permission levels.

Every tool has a Pydantic argument model (sent to the LLM as JSON Schema and used to validate
the call), a permission level and a function. READ tools run directly, WRITE tools need human
approval, ADMIN tools are never given to the agent.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

from ai_lab.agents.it_api import MockITService

USERNAME = r"^[a-z]+\.[a-z]+$"


class ToolError(Exception):
    """A tool failed in a way the model should see (e.g. an MCP tool returned an error)."""


class Permission(StrEnum):
    READ = "read"
    WRITE = "write"  # changes something: needs approval
    ADMIN = "admin"  # never allowed for the bot


class GetUserArgs(BaseModel):
    username: str = Field(pattern=USERNAME, description="Login name, e.g. asha.k")


class CheckTicketArgs(BaseModel):
    ticket_id: str = Field(pattern=r"^T-\d{4}$", description="Ticket id, e.g. T-1002")


class CreateTicketArgs(BaseModel):
    username: str = Field(pattern=USERNAME, description="User the ticket is for")
    title: str = Field(min_length=5, max_length=80)
    description: str = Field(min_length=5, max_length=500)
    priority: Literal["low", "medium", "high", "critical"]


class ResetPasswordArgs(BaseModel):
    username: str = Field(pattern=USERNAME, description="User whose password is reset")


class GrantAdminArgs(BaseModel):
    username: str = Field(pattern=USERNAME)
    system: str


@dataclass(frozen=True)
class Tool:
    """`args` = local Pydantic model (validated here). Tools from an MCP server have `args=None`
    and carry the server's JSON schema instead - the server validates. `func` may be sync or
    async."""

    name: str
    description: str
    args: type[BaseModel] | None
    permission: Permission
    func: Callable[..., Any]
    schema: dict[str, Any] | None = field(default=None, compare=False)

    def openai_schema(self) -> dict[str, Any]:
        schema = dict(self.schema) if self.args is None else self.args.model_json_schema()
        schema.pop("title", None)
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": schema},
        }


def it_tools(service: MockITService) -> dict[str, Tool]:
    tools = [
        Tool(
            "get_user",
            "Look up a user: name, department, whether the account is locked.",
            GetUserArgs,
            Permission.READ,
            service.get_user,
        ),
        Tool(
            "check_ticket",
            "Get a ticket's title, description, status, priority and reporter.",
            CheckTicketArgs,
            Permission.READ,
            service.check_ticket,
        ),
        Tool(
            "create_ticket",
            "Create a new IT ticket for a user.",
            CreateTicketArgs,
            Permission.WRITE,
            service.create_ticket,
        ),
        Tool(
            "reset_password",
            "Send a password reset link to a user and unlock the account.",
            ResetPasswordArgs,
            Permission.WRITE,
            service.reset_password,
        ),
        Tool(
            "grant_admin",
            "Give a user admin rights on a system.",
            GrantAdminArgs,
            Permission.ADMIN,
            service.grant_admin,
        ),
    ]
    return {t.name: t for t in tools}
