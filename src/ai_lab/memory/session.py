"""A chat session = agent + short-term memory (+ optional long-term memory)."""

from dataclasses import dataclass, field

from ai_lab.agents.agent import HelpdeskAgent
from ai_lab.memory.long_term import LongTermMemory
from ai_lab.memory.short_term import Compaction, ConversationMemory
from ai_lab.memory.tokens import messages_tokens


@dataclass
class TurnReport:
    user: str
    answer: str
    status: str
    tools: list[str]
    recalled: list[str]
    history_before: int  # estimated tokens of summary + history before compaction
    history_after: int
    compaction: Compaction | None
    prompt_tokens: int  # real prompt tokens of the turn's first model call (from the API)
    seconds: float
    extra: dict = field(default_factory=dict)


class ChatSession:
    def __init__(
        self,
        agent: HelpdeskAgent,
        memory: ConversationMemory,
        long_term: LongTermMemory | None = None,
    ) -> None:
        self.agent = agent
        self.memory = memory
        self.long_term = long_term

    def notes(self, recalled: list[str]) -> str:
        parts = []
        if self.memory.summary:
            parts.append("Summary of the earlier conversation:\n" + self.memory.summary)
        if recalled:
            parts.append(
                "Saved facts about the user (long-term memory):\n"
                + "\n".join(f"- {f}" for f in recalled)
            )
        return "\n\n".join(parts)

    async def ask(self, text: str) -> TurnReport:
        recalled = [f for f, _ in await self.long_term.recall(text)] if self.long_term else []
        result = await self.agent.run(
            text, history=self.memory.history(), notes=self.notes(recalled)
        )
        turn = result.turn_messages
        if result.status != "answered":  # keep only complete pairs in the history
            turn = [
                {"role": "user", "content": text},
                {"role": "assistant", "content": result.final},
            ]
        before = self.memory.tokens() + messages_tokens(turn)
        event = await self.memory.add_turn(turn)
        return TurnReport(
            text,
            result.final,
            result.status,
            [c.name for c in result.calls],
            recalled,
            before,
            self.memory.tokens(),
            event,
            result.first_prompt_tokens,
            result.seconds,
        )
