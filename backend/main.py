"""
FastAPI server for MeshEval.

Endpoints:
  GET  /health           - liveness check
  POST /evaluate         - run eval on a trace
  GET  /samples          - list built-in sample traces
  GET  /samples/{name}   - load a built-in sample trace
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from evaluator import JudgeClient, Turn, evaluate_trace


load_dotenv()

app = FastAPI(
    title="MeshEval",
    description="Eval tool for multi-agent conversation failures.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lazy-init the judge so the server can boot even if keys are missing,
# and fail clearly only when an eval is actually requested.
_judge: JudgeClient | None = None


def get_judge() -> JudgeClient:
    global _judge
    if _judge is None:
        _judge = JudgeClient()
    return _judge


SAMPLES_DIR = Path(__file__).parent.parent / "sample_traces"


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------

class TurnIn(BaseModel):
    role: str = Field(..., description="user | assistant | system")
    content: str
    agent_name: str | None = None


class EvalRequest(BaseModel):
    trace_id: str = Field(default="adhoc")
    user_intent: str
    trace: list[TurnIn]


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/evaluate")
def evaluate(req: EvalRequest) -> dict[str, Any]:
    if not req.trace:
        raise HTTPException(400, "trace must not be empty")
    if not req.user_intent.strip():
        raise HTTPException(400, "user_intent is required")

    turns = [Turn(role=t.role, content=t.content, agent_name=t.agent_name)
             for t in req.trace]
    try:
        judge = get_judge()
    except RuntimeError as e:
        raise HTTPException(500, str(e))

    report = evaluate_trace(req.trace_id, req.user_intent, turns, judge)
    return report.to_dict()

@app.post("/normalize")
def normalize(payload: dict) -> dict[str, Any]:
    """
    Last-resort LLM normalization when the frontend code-parser can't
    recognize the uploaded shape. Uses Gemini (Groq would also work).
    """
    raw = payload.get("raw")
    if raw is None:
        raise HTTPException(400, "'raw' is required")

    try:
        judge = get_judge()
    except RuntimeError as e:
        raise HTTPException(500, str(e))

    system_prompt = """You convert arbitrary chatbot conversation JSON into
a standard format. Return ONLY valid JSON with this exact shape:

{"trace": [{"role": "user"|"assistant"|"system", "content": "...", "agent_name": "..."}]}

The agent_name field is optional. Include it only for assistant turns that
clearly belong to a named agent in the source.
Map synonyms: "human"->"user", "ai"/"bot"->"assistant".
Preserve turn order. Do not invent content. Do not merge turns.
Do not wrap output in markdown code fences."""

    import json as _json
    user_prompt = (
        "Convert this to the standard format:\n\n"
        + _json.dumps(raw)[:20000]  # hard cap to prevent token explosions
    )

    try:
        from google.genai import types as genai_types
        resp = judge.gemini.models.generate_content(
            model="gemini-2.5-flash",
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                temperature=0.0,
            ),
        )
        parsed = _json.loads(resp.text or "{}")
        return {"trace": parsed.get("trace", [])}
    except Exception as e:
        raise HTTPException(500, f"normalization failed: {e}")


@app.get("/samples")
def list_samples() -> dict[str, list[str]]:
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    names = sorted(p.stem for p in SAMPLES_DIR.glob("*.json"))
    return {"samples": names}


@app.get("/samples/{name}")
def get_sample(name: str) -> dict[str, Any]:
    path = SAMPLES_DIR / f"{name}.json"
    if not path.exists():
        raise HTTPException(404, f"sample '{name}' not found")
    return json.loads(path.read_text())
