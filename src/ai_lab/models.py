"""Pydantic models: the support ticket (Day 9 activity) and the LLM's structured answer."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class Ticket(BaseModel):
    """A support ticket. Unknown fields are rejected so typos don't pass silently."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: int = Field(gt=0)
    email: EmailStr
    priority: int = Field(ge=1, le=5, description="1 = lowest, 5 = most urgent")
    tags: list[str] = Field(default_factory=list, max_length=10)

    @field_validator("tags")
    @classmethod
    def clean_tags(cls, tags: list[str]) -> list[str]:
        """Lower-case, trim, drop blanks and duplicates (keeping order); a tag has no spaces."""
        cleaned: list[str] = []
        for tag in tags:
            t = tag.strip().lower()
            if not t:
                continue
            if " " in t:
                raise ValueError(f"tag {tag!r} must be one word (use '-' instead of spaces)")
            if t not in cleaned:
                cleaned.append(t)
        return cleaned


class TriageResult(BaseModel):
    """What the LLM must return for a ticket (diagnostic task): validated, never trusted raw."""

    model_config = ConfigDict(extra="forbid")

    category: Literal["access", "hardware", "software", "network", "billing", "other"]
    priority: int = Field(ge=1, le=5)
    summary: str = Field(min_length=5, max_length=200)
