# Agentex – Phase 3: Task and Reminder Management

Adds to-do tasks and reminders to the local Agentex assistant. You can manage them by talking to the assistant ("Add a task to buy milk
tomorrow", "Remind me to call mum tomorrow at 5pm") or from the **Tasks** and **Reminders** screens in the app. Everything is stored in the
existing SQLite database and works fully offline. Nothing from Phases 1-2 was removed.

## 1. What you get

| Capability | Chat (agent tool) | App screen |
|---|---|---|
| Create a task (optional due date) | `create_task` | Tasks → "New task" |
| List tasks, filter by status and due date (today, tomorrow, this week, overdue) | `list_tasks` | Tasks → filters |
| Mark a task done | `complete_task` | ✔ button |
| Change title / description / due date | `update_task` | via chat |
| Delete a task (**needs your confirmation**) | `delete_task` | 🗑 → "Yes, delete" |
| Create a reminder (date **and** time) | `create_reminder` | Reminders → "Remind me to" |
| List reminders (due/overdue first, then upcoming) | `list_reminders` | Reminders + banner |
| Mark a reminder done / change it | `complete_reminder`, `update_reminder` | ✔ button / via chat |
| Delete a reminder (**needs your confirmation**) | `delete_reminder` | 🗑 → "Yes, delete" |

**Referring to an item:** by number (`#3`) or by key words. The matcher ignores filler words, so "the milk task", "my reminder about mum" and "milk" all find
"Buy milk" / "Call mum". If a reference matches several items, the assistant is told which ones and asks you; if it matches none, it says so.

## 2. How it fits the agent

```
you -> agent (11 tools: calculator + 5 task + 5 reminder) -> tool runs on SQLite -> agent reads the result -> answer
                                              |
                          delete_* never deletes: it records a pending action
                                              |
                  Confirm / Cancel buttons appear under the chat -> only YOUR click deletes
```

- Task and reminder tools keep the full "model reads the result" loop; only the calculator can skip the second model call.
- Destructive actions are confirmed by a human in code, not by the model. The delete tools only create a row in `pending_actions`; `PendingActions.resolve(id, confirm=True)`
  (called by the Confirm button) performs the deletion. A model that calls `delete_*` repeatedly, or says "I confirm", still deletes nothing.
- The repeat guard from Phase 2 also stops duplicate creation: an identical repeated `create_task` call is not executed a second time.
- Only your message and the final answer are stored in the conversation. After you click Confirm or Cancel, the outcome is added to the conversation.

## 3. Dates and times

Parsed by `utils/date_parser.py` (standard library only; local time, no time zones). The model passes the date text as you wrote it.

| You can write | Meaning |
|---|---|
| `2026-12-05`, `2026-12-05 14:30` | exact date / date and time |
| `tomorrow`, `day after tomorrow`, `friday`, `next monday` | a weekday means the next one after today (`monday` on a Monday = next week) |
| `december 5`, `5 dec`, `5th of december`, `december 5 2027` | a date without a year that has passed means next year |
| `in 30 minutes`, `in 2 hours`, `in an hour`, `in 3 days`, `in 2 weeks` | relative to now |
| `5pm`, `5:30pm`, `17:30`, `noon`, `midnight` | time of day; a time alone means the next time it occurs |
| `tomorrow at 5pm`, `5pm tomorrow` | combinations |

Rejected on purpose, with a message that says how to fix it: `at 5` / `5:30` without am/pm (ambiguous), `12/05/2026` (ambiguous day/month order),
a reminder with no time, a reminder in the past, `february 30`, unreadable text. Tasks accept a date without a time; reminders always need date **and** time.

## 4. Reminders: what they do and do not do

- Reminders are **stored, not scheduled**. Nothing pops up while the app is closed, and there is no background scheduler.
- Every time the page loads or you interact with it, a banner at the top lists **due and overdue reminders**, including ones whose time passed while the app was closed. Click **Done** to clear one.
- An open but idle page does not refresh by itself (Streamlit only reruns on interaction). Reload the page or click anything to check.

## 5. Using it

1. Update the project files (section 9). No new packages are needed.
2. `streamlit run app.py`. The database upgrades itself on start (new tables are created if missing; existing data is untouched).
3. Use the **View** switch at the top of the sidebar: 💬 Chat, ✅ Tasks, ⏰ Reminders.
4. Try in chat: "Add a task to buy milk tomorrow", "What tasks do I have?", "Mark the milk task as done", "Remind me to call mum tomorrow at 5pm",
   "Delete the milk task" (then click **Confirm** or **Cancel** under the chat).

## 6. Verification status

**Verified on the target machine (Windows, Python 3.11, real SQLAlchemy / LangGraph, Qwen3 4B instruct build):**

| Check | Result |
|---|---|
| Unit tests (`pytest -v`) | **270 passed** |
| Live tests with the real model (`pytest -m integration -v`) | **21 passed**: task create / list / complete / delete-with-confirmation, reminder create / move / clear / delete-with-confirmation, calculator with 11 tools, no-tool questions |
| First-call tool choice (`scripts/tool_probe_tasks.py`, 18 prompts) | 17/18 acceptable; no wrong-tool calls; no false tool calls on the 4 general questions |

**Built and tested in the sandbox:** the date parser, the stores against a real SQLite database, the tools, the confirmation flow and whole conversations with a scripted model
(about 90 tests). The UI logic was smoke-tested against a mock Streamlit.

**Not yet verified:** real Streamlit rendering (click through Tasks, Reminders, the overdue banner and a delete confirmation), and latency with 11 tools
(`python scripts/benchmark.py --label phase3 --out phase3.json`). The last full live run took 1 h 20 min, against 5-6 min earlier; run `pytest -m integration -v --durations=10`
to see which tests were slow.

## 7. What was learned with the real model

These shaped the final prompt wording and code, and explain some behaviour you may see:

- **The model may look an item up first** ("Delete my reminder about mum" → `list_reminders` → action). This is valid and costs one extra model call (about 10 s).
- **It may ask in chat before acting** ("Do you want me to delete it?"). You answer once and the Confirm button then appears. This is a second safety layer, not an error.
- **It once wrote "I have deleted your reminder" without calling any tool** (an earlier prompt version). The prompt now forbids claiming an action without the tool call, but a 4B model can still slip.
  **The "🔧 Using …" lines under the chat are the source of truth**; if no delete/complete/update line appears, nothing changed.
- **It copies the user's words into the tool argument** ("the milk task"). The matcher therefore ignores filler words; a literal match would have failed.
- Tool-call turns cost about 10-20 s on CPU, and a lookup-then-act request takes 3 model calls (about 25-30 s).
- The tool prompt is larger (about 1,800 tokens against about 640 before); Ollama's prompt cache hides most of the cost.
- Wording is sensitive: "I called mum, clear that reminder" sometimes triggers no tool, while "Mark the mum reminder as done" works reliably.

## 8. Limitations

- Tool choice depends on a 4B model; occasional misses and extra clarifying questions are expected. `scripts/tool_probe_tasks.py` measures this; `scripts/tool_probe_bisect.py` and `scripts/reminder_debug.py` show what the model says and does.
- No background alerts (section 4); local time only; no recurring reminders.
- The assistant's rules still report personal notes, weather and file summaries as "not available yet".
- Deleting from the app screens uses a simple "Yes, delete / Cancel" step; deleting through chat uses the pending-action flow.
- `OLLAMA_NUM_CTX=4096` leaves less room for long chats with the larger tool prompt; raising it costs RAM (not tested).

## 9. Files

**New:** `utils/date_parser.py`, `utils/context.py`, `database/store_utils.py`, `database/task_store.py`, `database/reminder_store.py`, `database/pending_store.py`,
`tools/_common.py`, `tools/pending.py`, `tools/task_tools.py`, `tools/reminder_tools.py`, `tools/services.py`,
`scripts/tool_probe_tasks.py`, `scripts/tool_probe_bisect.py`, `scripts/reminder_debug.py`,
`tests/unit/test_date_parser.py`, `test_task_store.py`, `test_reminder_store.py`, `test_pending_actions.py`, `test_task_reminder_tools.py`, `test_agent_tasks.py`,
`tests/integration/test_tasks_live.py`

**Modified:** `database/schema.sql` (adds `tasks`, `reminders`, `pending_actions`), `tools/registry.py` (confirmation support), `agent/graph.py`, `agent/agent.py`
(confirmation events, conversation context), `agent/prompts.py` (tool rules), `app.py` (views, banner, confirmations), `tests/unit/helpers.py` (`make_engine`), `tests/unit/test_prompts.py`.

## 10. Troubleshooting

| Symptom | Fix |
|---|---|
| The assistant says it did something but nothing changed | Look at the "🔧 Using …" lines under the chat: no action tool line means nothing happened. Rephrase ("Mark the mum reminder as done") |
| "No task matches …" | The words are not in any title; use the number (`#3`) or other key words |
| "matches several tasks" | Use the task number or more of the title |
| "ambiguous (am or pm?)" | Write `5pm`, `5:30pm` or `17:30` |
| A deletion never happens | It waits for **Confirm** under the chat (chat view); Cancel or ignoring it deletes nothing |
| It asks "do you want me to delete it?" | Answer "yes"; the Confirm button then appears |
| Missed reminders do not appear | Reload the page; the banner appears at the top of every view |
| Replies or tests are very slow | Check `ollama ps` and other CPU-heavy programs; run `pytest -m integration -v --durations=10`; consider `OLLAMA_NUM_PREDICT=400` |
