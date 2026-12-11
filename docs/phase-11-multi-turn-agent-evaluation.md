# Phase 11: Multi-turn agent evaluation

## 1. The problem

Single question → single answer tests miss the failures users hit most in chat
products: the assistant forgets the user's name three turns later, misreads "what
about the second one?", or keeps an outdated fact after the user corrected it.
These are **conversation-level** failures. They only appear when you evaluate a
turn *in the context of the turns before it*.

## 2. Why each piece exists

| Piece | Why |
|---|---|
| **Session per conversation** | Every turn is its own trace; all turns share a `session_id` (`conv-…`), so Langfuse can replay the conversation. |
| **Sliding history window** (12 messages) | Real systems cannot send unlimited history. When turns are cut, the trace is tagged `history_truncated`, the usual hidden cause of "it forgot". |
| **Context-loss heuristic** | A regex flags replies like "what are you referring to?" when the history clearly contains the referent (`possible_context_loss`). Cheap, imperfect, useful as a first signal. |
| **`context_retention` judge** | Given the history and the facts the turn must remember, does the reply use them correctly? |
| **Scripted conversations** (`multiturn-v1`, 8 conversations, 22 turns) | Repeatable tests across categories: single_turn, multi_turn, context_retention, ambiguous_followup, contradiction. |

## 3. What a scripted conversation looks like

```json
{
  "id": "mt-003", "category": "context_retention",
  "turns": [
    {"user": "I'm planning a trip to Kyoto in April. I'm vegetarian and I hate crowds.", "expected_behavior": "answer"},
    {"user": "Can you suggest something to do on my first day?",
     "must_remember": ["The user is going to Kyoto", "The user dislikes crowds"]},
    {"user": "What should I eat for dinner?", "key_facts": ["vegetarian|veg"],
     "must_remember": ["The user is vegetarian", "The trip is in Kyoto"]}
  ]
}
```

(Empty fields omitted.) Per turn, the runner
applies `non_empty`, `correctness` when `key_facts` exist, `expected_behavior`
when set, and `context_retention` when `must_remember` is set.

## 4. Architecture

```
POST /api/agent/chat {session_id?, model, message}
   ├── load turns for session from SQLite
   ├── window = last 12 messages (tag history_truncated if cut)
   ├── system prompt agent-system v1 + window + new message ─► model (purpose "agent")
   ├── store both turns; flag possible_context_loss
   └── trace "agent-turn" in session <session_id>, tags agent[, history_truncated]

POST /api/agent/evaluations {models, limit}
   for model, for conversation (fresh session each), for turn:
       chat() ─► evaluate turn with history ─► store
   summary: per evaluator, pass_rate_by_category, possible_context_loss_turns
```

## 5. Files

```
backend/app/agent/conversation.py         AgentService: chat, history, start_eval, _run_eval, summarize
datasets/multiturn_eval_dataset.json      8 conversations
backend/app/evaluation/llm_judge.py       ContextRetention
frontend/src/pages/MultiTurn.tsx          chat UI, conversation list/replay, evaluation runs
```

## 6. Function by function

- `chat(session_id, model, message)`: builds the window, calls the model through the gateway, persists turns, returns `reply`, `turn`, `history_truncated`, `possible_context_loss`, `trace_url`.
- `history(session_id)`: ordered turns from `conversation_turns`.
- `_run_eval(...)`: each conversation runs in a **new session** (no leakage between tests); each turn is evaluated with `EvalCase.history` and `must_remember`.
- `summarize(run_id)`: the offline `aggregate()` plus `pass_rate_by_category` (which kind of conversation fails) and the count of possible context-loss turns.
- `ContextRetention.score`: rubric 1-5 on "uses the earlier facts correctly"; the judge sees the full history.

## 7. Commands

```bash
# talk to it
S=$(curl -s localhost:8000/api/agent/chat -H 'content-type: application/json' \
  -d '{"model":"llama3.2:3b","message":"Hi, I am Arjun and I live in Pune."}' | python3 -c "import json,sys;print(json.load(sys.stdin)['session_id'])")
curl -s localhost:8000/api/agent/chat -H 'content-type: application/json' \
  -d "{\"session_id\":\"$S\",\"model\":\"llama3.2:3b\",\"message\":\"What city do I live in?\"}" | python3 -m json.tool

# scripted evaluation (8 conversations × 1 model ≈ 10-20 min on a MacBook Air)
curl -s localhost:8000/api/agent/evaluations -H 'content-type: application/json' -d '{"models":["llama3.2:3b"]}'
```

Or use the **Multi-turn** page.

## 8. How to verify

- The second reply mentions Pune; `GET /api/agent/conversations/$S` shows both turns.
- Send 7+ messages in one session: the response reports `history_truncated: true` and the Langfuse trace carries the tag. Ask about something from the first message; it is often forgotten, as designed.
- The evaluation run summary has `pass_rate_by_category`. Contradiction and ambiguous follow-up categories are typically the weakest for 3B models.

## 9. What Langfuse shows

**Sessions → conv-…**: every turn in order, input and output, with latency per
turn. Each turn's generation shows exactly which history messages were sent (so
you can *see* truncation). Scores `context_retention`, `correctness` per turn.
Filter traces by tag `history_truncated` to find conversations at risk.

## 10. What Prometheus / Grafana show

`llm_requests_total{purpose="agent"}` and `llm_inference_duration_seconds{purpose="agent"}`.
Watch latency grow with turn number: each turn sends more history tokens
(`llm_tokens_total{type="input"}` rises faster than output). That is the cost of
memory in chat systems.

## 11. Trade-offs and limitations

- The window is message-count based; production systems count tokens and often summarise old turns instead of dropping them (which creates a new failure mode: lossy summaries).
- The context-loss regex has false positives and negatives; it is a triage signal, not a metric.
- Scripted user turns do not react to the assistant. Real users do; "simulated users" (another LLM playing the user) are the next step, with their own reliability problems.
- 22 turns is a small sample; read the individual failures.

## 12. Exercise

Write a new conversation in `multiturn_eval_dataset.json` where the user changes
their mind ("Book for Tuesday… actually, make it Thursday… which day did I pick?").
Run the evaluation for two models. Which one tracks the correction?
