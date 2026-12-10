"""LLM-as-a-judge with a binary pass/fail rubric, plus calibration against human labels.

Following the "start from error analysis" advice: the judge checks ONE well-defined failure
mode, answers pass/fail (not a 1-10 score), writes a short critique first, and is trusted only
after its verdicts have been compared with human labels (agreement, Cohen's kappa, and how many
real failures it catches).
"""

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ai_lab.structured import structured_call

CORRECTNESS = """You grade answers of a company policy Q&A bot. Judge ONE thing: does the bot's
answer give the employee the correct and complete answer that the reference policy text gives?

PASS when:
- the answer states the fact(s) from the reference that answer the question (numbers, limits,
  conditions) without contradicting it; extra correct detail is fine; wording may differ.
- for a question the policies do not cover (reference says so), the bot says it doesn't know
  and does not invent an answer.
FAIL when:
- the bot says it doesn't know although the reference answers the question (missed answer);
- a number, limit, name or condition is wrong, or a key condition from the reference is missing;
- the bot invents an answer for a question the policies do not cover.

Ignore citation format and style. Write a one or two sentence critique first, then the verdict.

Example 1 - question "How long are deleted files kept?", reference "Deleted files can be restored
from the recycle bin for 93 days.", answer "I don't know." -> FAIL (missed answer).
Example 2 - question "Hotel limit in Mumbai?", reference "INR 6,000 per night, or INR 9,000 per
night in metro cities (Mumbai, ...)", answer "INR 9,000 per night [business-travel#3]" -> PASS."""

GROUNDED = """You check answers of a company policy Q&A bot for ONE failure: unsupported content.
Given the policy excerpts the bot saw and its answer, decide whether every factual claim in the
answer is supported by the excerpts.
PASS: every claim is stated in (or directly follows from) the excerpts, or the bot says it
doesn't know. FAIL: the answer contains any fact, number or rule that is not in the excerpts.
Write a one or two sentence critique first, then the verdict."""


class Verdict(BaseModel):
    critique: str = Field(max_length=600)
    verdict: Literal["pass", "fail"]


@dataclass
class JudgeResult:
    passed: bool | None  # None = the judge call failed
    critique: str
    tokens: int


async def judge_correctness(client, model: str, question: str, reference: str, answer: str):
    user = (
        f"<question>{question}</question>\n<reference>{reference}</reference>\n"
        f"<answer>{answer}</answer>"
    )
    return await _judge(client, model, CORRECTNESS, user)


async def judge_grounded(client, model: str, answer: str, excerpts: list[str]):
    ctx = "\n".join(f"<excerpt>{e}</excerpt>" for e in excerpts) or "(no excerpts)"
    return await _judge(
        client, model, GROUNDED, f"<excerpts>\n{ctx}\n</excerpts>\n<answer>{answer}</answer>"
    )


async def _judge(client, model: str, system: str, user: str) -> JudgeResult:
    r = await structured_call(
        client,
        model,
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        Verdict,
        max_attempts=2,
        temperature=0,
    )
    tokens = r.usage.input_tokens + r.usage.output_tokens
    if not r.valid:
        return JudgeResult(None, "; ".join(r.errors)[:200], tokens)
    return JudgeResult(r.value.verdict == "pass", r.value.critique, tokens)


def calibration(human: list[bool], judge: list[bool]) -> dict:
    """Compare judge verdicts with human labels (True = pass). Failures are the positive class:
    what matters most is that the judge catches the answers a human would fail."""
    if len(human) != len(judge) or not human:
        raise ValueError("need the same, non-zero number of human and judge labels")
    n = len(human)
    both_pass = sum(h and j for h, j in zip(human, judge, strict=True))
    both_fail = sum((not h) and (not j) for h, j in zip(human, judge, strict=True))
    judge_missed = sum((not h) and j for h, j in zip(human, judge, strict=True))  # human fail
    judge_extra = sum(h and (not j) for h, j in zip(human, judge, strict=True))  # human pass
    agreement = (both_pass + both_fail) / n
    p_h, p_j = sum(human) / n, sum(judge) / n
    expected = p_h * p_j + (1 - p_h) * (1 - p_j)
    kappa = 1.0 if expected == 1 else (agreement - expected) / (1 - expected)
    human_fails = both_fail + judge_missed
    human_passes = both_pass + judge_extra
    return {
        "n": n,
        "agreement": round(agreement, 3),
        "kappa": round(kappa, 3),
        "fail_recall": round(both_fail / human_fails, 3) if human_fails else None,  # TPR
        "pass_recall": round(both_pass / human_passes, 3) if human_passes else None,  # TNR
        "confusion": {
            "both_pass": both_pass,
            "both_fail": both_fail,
            "judge_pass_human_fail": judge_missed,
            "judge_fail_human_pass": judge_extra,
        },
    }
