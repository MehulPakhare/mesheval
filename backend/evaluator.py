"""
MeshEval core evaluator.

Detects three failure modes in multi-agent conversations:
  1. handoff_loss        - context dropped when one agent hands off to another
  2. task_drift          - conversation wanders away from the user's original intent
  3. premature_closure   - conversation ends while the user's task is unresolved

Uses two LLM judges (Gemini + Groq Llama) and only flags a failure when both
judges agree, reporting inter-judge agreement as a confidence score.
This dual-judge design is deliberate: single-judge LLM eval is noisy, and
reporting agreement gives the user an honest confidence signal.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, asdict
from typing import Any

from google import genai
from google.genai import types as genai_types
from groq import Groq


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Turn:
    """A single message in a multi-agent conversation trace."""
    role: str          # "user" | "assistant" | "system"
    content: str
    agent_name: str | None = None  # e.g. "billing_agent", "support_agent"


@dataclass
class FailureFlag:
    """One detected failure in the trace."""
    failure_type: str            # handoff_loss | task_drift | premature_closure
    turn_index: int              # which turn triggered the flag
    severity: str                # low | medium | high
    evidence: str                # short quote from the trace
    explanation: str             # what went wrong in one sentence
    suggested_fix: str           # what the team should change
    gemini_agreed: bool
    groq_agreed: bool

    @property
    def confidence(self) -> str:
        if self.gemini_agreed and self.groq_agreed:
            return "high"
        if self.gemini_agreed or self.groq_agreed:
            return "low"
        return "none"


@dataclass
class EvalReport:
    """Full eval report for one trace."""
    trace_id: str
    user_intent: str
    total_turns: int
    failures: list[FailureFlag] = field(default_factory=list)
    overall_score: float = 0.0   # 0.0 (broken) to 1.0 (clean)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for f_dict, f_obj in zip(d["failures"], self.failures):
            f_dict["confidence"] = f_obj.confidence
        return d


# ---------------------------------------------------------------------------
# Judge prompt
# ---------------------------------------------------------------------------

JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of multi-agent AI conversations.

You look for three specific failure modes. Nothing else.

1. handoff_loss: Agent A passes the user to Agent B, but Agent B asks the user
   to repeat information Agent A already collected, OR Agent B starts from
   scratch ignoring what Agent A learned. Flag the turn where Agent B responds
   after the handoff.

2. task_drift: The user stated an intent in their first turn. Somewhere in the
   conversation, the agents drift into small talk, unrelated offers, or
   tangents and never return to the original intent. Flag the turn where the
   drift starts.

3. premature_closure: An agent says goodbye, confirms completion, or ends the
   conversation while the user's original intent is still clearly unresolved.
   Flag the closing turn.

You will receive:
  - user_intent: what the user originally wanted
  - trace: a numbered list of turns with role and agent_name

Return ONLY valid JSON with this exact schema:
{
  "failures": [
    {
      "failure_type": "handoff_loss" | "task_drift" | "premature_closure",
      "turn_index": <integer, 0-indexed>,
      "severity": "low" | "medium" | "high",
      "evidence": "<short direct quote from that turn, max 25 words>",
      "explanation": "<one sentence, max 30 words>",
      "suggested_fix": "<one concrete sentence, max 30 words>"
    }
  ]
}

If no failures, return {"failures": []}.
Do not wrap the JSON in markdown code fences. Do not add commentary.
"""


# ---------------------------------------------------------------------------
# LLM clients
# ---------------------------------------------------------------------------

class JudgeClient:
    """Wraps Gemini and Groq so they have the same interface."""

    def __init__(self) -> None:
        gemini_key = os.getenv("GEMINI_API_KEY")
        groq_key = os.getenv("GROQ_API_KEY")
        if not gemini_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to backend/.env"
            )
        if not groq_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to backend/.env"
            )
        self.gemini = genai.Client(api_key=gemini_key)
        self.groq = Groq(api_key=groq_key)

    def judge_with_gemini(self, user_intent: str, trace: list[Turn]) -> dict:
        prompt = _build_user_prompt(user_intent, trace)
        resp = self.gemini.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                response_mime_type="application/json",
                temperature=0.1,
            ),
        )
        return _parse_json_safely(resp.text or "")

    def judge_with_groq(self, user_intent: str, trace: list[Turn]) -> dict:
        prompt = _build_user_prompt(user_intent, trace)
        resp = self.groq.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        return _parse_json_safely(resp.choices[0].message.content or "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_user_prompt(user_intent: str, trace: list[Turn]) -> str:
    lines = [f"user_intent: {user_intent}", "", "trace:"]
    for i, t in enumerate(trace):
        agent = f" ({t.agent_name})" if t.agent_name else ""
        lines.append(f"[{i}] {t.role}{agent}: {t.content}")
    return "\n".join(lines)


def _parse_json_safely(text: str) -> dict:
    """Strip code fences if the model added them, then parse."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("```", 2)[-1]
        if cleaned.startswith("json"):
            cleaned = cleaned[4:]
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {"failures": []}


def _failure_key(f: dict) -> tuple[str, int]:
    """Used to check if two judges flagged the same failure."""
    return (f.get("failure_type", ""), int(f.get("turn_index", -1)))


# ---------------------------------------------------------------------------
# Main eval function
# ---------------------------------------------------------------------------

def evaluate_trace(
    trace_id: str,
    user_intent: str,
    trace: list[Turn],
    judge: JudgeClient | None = None,
) -> EvalReport:
    """Run both judges and return a merged report with agreement scores."""
    if judge is None:
        judge = JudgeClient()

    gemini_out = judge.judge_with_gemini(user_intent, trace)
    groq_out = judge.judge_with_groq(user_intent, trace)

    gemini_failures = {_failure_key(f): f for f in gemini_out.get("failures", [])}
    groq_failures = {_failure_key(f): f for f in groq_out.get("failures", [])}

    all_keys = set(gemini_failures) | set(groq_failures)
    merged: list[FailureFlag] = []
    for key in sorted(all_keys, key=lambda k: (k[1], k[0])):
        g = gemini_failures.get(key)
        q = groq_failures.get(key)
        source = g or q
        assert source is not None
        merged.append(FailureFlag(
            failure_type=source["failure_type"],
            turn_index=int(source["turn_index"]),
            severity=source.get("severity", "medium"),
            evidence=source.get("evidence", ""),
            explanation=source.get("explanation", ""),
            suggested_fix=source.get("suggested_fix", ""),
            gemini_agreed=g is not None,
            groq_agreed=q is not None,
        ))

    high_conf = [f for f in merged if f.confidence == "high"]
    score = max(0.0, 1.0 - 0.25 * len(high_conf))

    if not merged:
        summary = "No failures detected by either judge."
    elif not high_conf:
        summary = (
            f"{len(merged)} potential issue(s) flagged by one judge only. "
            "Low confidence."
        )
    else:
        types = sorted({f.failure_type for f in high_conf})
        summary = (
            f"{len(high_conf)} high-confidence failure(s) detected: "
            f"{', '.join(types)}."
        )

    return EvalReport(
        trace_id=trace_id,
        user_intent=user_intent,
        total_turns=len(trace),
        failures=merged,
        overall_score=score,
        summary=summary,
    )
