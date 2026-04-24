# MeshEval

**Catches the multi-agent failure modes your unit tests miss: handoff loss, task drift, and premature closure.**

Built after shipping a production multi-agent voice system handling 500+ calls a day at 85% task completion. These are the three failure modes I saw in the wild that unit tests and single-turn evals do not catch, and that is what this tool is opinionated about.

## What it detects

| Failure | What it looks like |
| --- | --- |
| **Handoff loss** | Agent A transfers to Agent B. Agent B asks the user to repeat information Agent A already collected. |
| **Task drift** | User wanted X. Five turns later the conversation is about Y and never came back to X. |
| **Premature closure** | The agent says "glad we got that sorted" while the user's original problem is clearly unresolved. |

## Why dual-judge

LLM-as-judge is noisy. MeshEval runs **two** independent judges (Gemini 1.5 Flash and Groq-hosted Llama 3.3 70B) and reports:
- **High confidence** when both judges flag the same failure on the same turn
- **Low confidence** when only one judge flags it

This turns judge disagreement into a useful signal instead of hiding it.

## Quickstart

Prereqs: Python 3.10+, free API keys from [Google AI Studio](https://aistudio.google.com/apikey) and [Groq](https://console.groq.com/keys).

```bash
# 1. Clone and enter
git clone https://github.com/<you>/mesheval && cd mesheval

# 2. Backend
cd backend
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env    # then edit .env with your keys
uvicorn main:app --reload

# 3. Frontend (new terminal)
cd frontend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`, pick a sample trace from the sidebar, click Run eval.

## Trace format

```json
{
  "user_intent": "Get a refund for order #A48219",
  "trace": [
    {"role": "user", "content": "..." },
    {"role": "assistant", "agent_name": "triage_agent", "content": "..."},
    {"role": "assistant", "agent_name": "refunds_agent", "content": "..."}
  ]
}
```

The `agent_name` field is what makes this multi-agent aware. Handoff-loss detection depends on it.

### Trace normalization

MeshEval accepts conversation JSON in several shapes. For known shapes
(OpenAI messages, LangChain chat_history, CrewAI tasks, MeshEval native),
parsing is deterministic and instant. For unknown shapes, MeshEval falls
back to an LLM to normalize. The LLM fallback is slower (one extra API
call) and can occasionally hallucinate. If your trace format is stable,
prefer converting it to the MeshEval format once on your side rather than
relying on LLM normalization in production.

## Limitations

- Judge agreement is a proxy for correctness, not a guarantee. Two judges can be confidently wrong.
- Detects only the three listed failure modes. Hallucination, tool-call errors, and safety violations are out of scope (for now).
- Free-tier rate limits on Gemini and Groq will slow down bulk evaluation. Batching and caching are not yet implemented.

## Roadmap

- Tool-call correctness checks (did the agent call the right tool with the right args?)
- Batch mode for evaluating a dataset of traces
- LangGraph and CrewAI trace adapters
- Regression view: compare two runs of the same agent system

## License

MIT.
