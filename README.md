# Agentex – Local-First Personal AI Assistant

A local-first personal AI assistant built with Python, Streamlit, Ollama, LangChain, LangGraph, and SQLite.

Designed and optimized for a **CPU-only Windows machine with 16 GB RAM**. Agentex runs locally without paid API services or external AI API keys.

**Current status: Phase 3 – Task and Reminder Management implemented; local verification pending.**

## Project Overview

Agentex is being developed in phases, with each phase extending the capabilities of the previous one.

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Basic AI chat, conversation management, and SQLite persistence | Completed |
| Phase 2 | LangGraph agent workflow and calculator tool integration | Completed | CPU inference optimization, performance metrics, benchmarking, and faster tool execution | Completed | Future | Tasks, reminders, notes, and additional assistant tools | Planned |

## 1. Features

### Phase 1 – Core Assistant

- Streamlit-based conversational interface.
- Local LLM inference using Ollama and Qwen3.
- Create, switch, and delete conversations.
- Persistent conversation history using SQLite.
- Conversation isolation using conversation IDs.
- Ollama connection and model availability checks.
- Error handling for model connection and generation failures.
- Reasoning-text filtering to prevent Qwen3 internal reasoning from appearing in responses.
- Configuration through environment variables.

### Phase 2 – AI Agent and Tool Calling

- LangGraph-based agent workflow.
- Model-driven tool selection.
- Calculator tool integration.
- Structured tool calling.
- Fallback parsing for text-generated tool calls.
- Tool argument validation.
- Safe mathematical expression evaluation without Python `eval()`.
- Multi-step agent execution.
- Tool result feedback to the model.
- Tool error handling and recovery.
- Iteration limits and recursion protection.
- Tool execution progress displayed in Streamlit.
- Persistent user messages and final assistant responses.
- Identified hidden reasoning generation as the main CPU inference bottleneck.
- Tested a non-thinking Qwen3 instruct model.
- Optimized model prompts for reliable calculator tool selection.
- Added per-request performance metrics.
- Added model warm-up at application startup.
- Improved conversation history trimming for prompt-prefix reuse.
- Added repeated tool-call protection.
- Added optional direct calculator result responses.
- Added optional output token limits.
- Added configurable CPU thread control.
- Added benchmarking and model diagnostic scripts.

No existing features from Phases 1 and 2 were removed.

### Phase 3 – Task and Reminder Management

- Manage tasks and reminders through natural-language chat or dedicated **Tasks** and **Reminders** screens.
- Create tasks with optional due dates.
- List and filter tasks by status and due date (today, tomorrow, this week, and overdue).
- Complete, update, and delete tasks.
- Create reminders with a required date and time.
- List reminders with due and overdue items shown before upcoming items.
- Complete, update, and delete reminders.
- Resolve tasks and reminders by item number or part of the title; ambiguous matches are returned for clarification.
- Persist tasks, reminders, and pending deletion actions in the existing SQLite database.
- Require an explicit human confirmation in the chat before a chat-requested deletion is executed.
- Show due and overdue reminders in a banner when the app loads or reruns.

Task and reminder tools use the agent's full tool-result feedback loop. The optional direct calculator-answer path does not bypass the model's handling of task or reminder results.


## 2. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core application development |
| Streamlit | User interface |
| Ollama | Local LLM inference |
| Qwen3 4B Instruct | Local language model |
| LangChain | LLM integration |
| LangGraph | Agent workflow orchestration |
| SQLite | Conversation persistence |
| pytest | Unit and integration testing |
| httpx | HTTP communication |
| Conda | Python environment management |

## 3. Project Structure

```text
Agentex/
│
├── agent/
│   ├── agent.py
│   ├── graph.py
│   ├── state.py
│   ├── tool_parsing.py
│   └── prompts.py
│
├── database/
│   ├── db.py
│   └── schema.sql
│
├── llm/
│   ├── ollama_client.py
│   └── think_filter.py
│
├── memory/
│   └── conversation_memory.py
│
├── tools/
│   ├── registry.py
│   └── calculator_tool.py
│
├── utils/
│   ├── logger.py
│   └── metrics.py
│
├── scripts/
│   ├── diagnose_ollama.py
│   ├── benchmark.py
│   └── tool_probe.py
│
├── tests/
│   ├── unit/
│   │   ├── test_date_parser.py
│   │   ├── test_task_store.py
│   │   ├── test_reminder_store.py
│   │   ├── test_pending_actions.py
│   │   ├── test_task_reminder_tools.py
│   │   └── test_agent_tasks.py
│   └── integration/
│
├── data/
│   ├── assistant.db
│   └── assistant.log
│
├── app.py
├── config.py
├── main.py
├── requirements.txt
├── requirements.lock.txt
├── pytest.ini
├── .gitignore
└── README.md
```

## 4. Windows Installation and Setup

### Prerequisites

- Windows 10/11.
- Python 3.11.
- Miniconda or Anaconda.
- Ollama installed and running.
- At least 16 GB RAM recommended for the target configuration.

### Step 1: Create and activate the environment

```bat
conda create -n agent python=3.11 -y
conda activate agent
```

### Step 2: Install dependencies

```bat
pip install -r requirements.txt
```

### Step 3: Download the Ollama model

For the optimized configuration, use the non-thinking Qwen3 4B instruct build:

```bat
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

The exact model tag should be verified against the Ollama model library.

### Step 4: Start Agentex

```bat
streamlit run app.py
```

### Optional commands

```bat
python main.py --check
python main.py
pytest -v
pytest -m integration -v
```

## 5. Application Architecture

### Phase 1 – Chat workflow

```text
User
  |
  v
Streamlit Interface
  |
  v
Assistant
  |
  v
Conversation History (SQLite)
  |
  v
System Prompt + User Message
  |
  v
Ollama LLM
  |
  v
Response Filtering
  |
  v
Streamlit Interface
  |
  v
Save Conversation
```

Streamlit session state maintains the current conversation ID. Conversation messages are stored persistently in SQLite.

### Phase 2 – Agent workflow

```text
User Message
     |
     v
  [Agent]
     |
     |-- No tool needed
     |       |
     |       v
     |   Final Answer
     |
     |-- Tool required
             |
             v
          [Tools]
             |
             v
       Validate Arguments
             |
             v
       Execute Calculator
             |
             v
       Return Tool Result
             |
             v
          [Agent]
             |
             v
        Final Answer
```

The model decides whether a tool is required. There is no keyword-based routing.

The calculator supports:

- Addition, subtraction, multiplication, and division.
- Exponents.
- Parentheses.
- Decimal values.
- Percentage calculations.

Examples:

```text
15% of 8500
8500 * 15%
(250 + 150) * 2
1000 / 4
2 ^ 10
```

The calculator uses a dedicated expression parser rather than Python `eval()`.

Tool errors are returned to the model for explanation or recovery. Iteration limits and repeated-tool-call protection prevent unnecessary execution loops.

### Phase 3 – Task and reminder workflow

```text
User message
    |
    v
  Agent
    |
    v
Select task/reminder tool
    |
    v
Validate arguments and date/time
    |
    v
SQLite store
    |
    v
Return tool result to agent
    |
    v
Final response
```

For chat-based deletion, the delete tool creates a pending action rather than deleting immediately. The app displays **Confirm** and **Cancel** controls; only the user's Confirm action executes the deletion. A model response saying it has confirmed is not sufficient.

## 6. Performance Optimization

### 6.1 Performance investigation

The initial Qwen3 4B thinking build generated substantial hidden reasoning even when thinking was disabled.

The investigation identified that generated tokens, rather than application processing, were responsible for most of the response time.

Key findings:

- Approximately 96% of generated tokens were hidden reasoning.
- Generation speed was approximately 5 tokens per second.
- Application overhead was approximately 0.01–0.06 seconds per request.
- Calculator requests sometimes failed to use the calculator because the thinking build generated its own arithmetic answer.
- Model calls were already close to the minimum required.

### 6.2 Benchmark results

Measured on the target CPU-only machine using Ollama 0.40.18, Q4_K_M, and a 4096-token context.

| Prompt | Thinking build | Instruct build – Tool + Second Call | Instruct build – Direct Tool Answer |
|---|---:|---:|---:|
| Who is Cristiano Ronaldo? | 170.8 s | 7.9 s | 12.3 s |
| Explain what an AI agent is | 34.1 s | 12.6 s | 11.6 s |
| Calculate 15% of 8500 | 104.4 s | 9.9 s | 5.0 s |
| What is 1250 + 3750? | 291.0 s | 10.8 s | 7.3 s |
| Calculate 20% of 5000 and add 750 | 113.5 s | 12.3 s | 6.2 s |
| Follow-up: Ronaldo again | 285.0 s | 7.8 s | 10.6 s |
| Follow-up: which team does he play for? | 138.8 s | 3.8 s | 9.0 s |
| Follow-up: what was my previous question? | 57.3 s | 3.2 s | 3.2 s |
| **Total** | **~1,195 s** | **~68 s** | **~65 s** |

Additional observations:

- Hidden reasoning in the instruct build: 0 tokens.
- Calculator usage: 3 out of 3 calculator prompts.
- Live integration suite: approximately 30 minutes initially, reduced to 99 seconds.
- Final validation: 180 unit tests and 10 integration tests passed.

The timings are machine-specific and based on one run per prompt.

### 6.3 Optimizations implemented

| Optimization | Description |
|---|---|
| Non-thinking instruct model | Removes unnecessary reasoning-token generation |
| Model-specific prompt rules | Applies answer-only instructions only to thinking-capable Qwen3 builds |
| Performance metrics | Measures model, tool, and application execution time |
| Direct tool answer | Optionally returns successful calculator results without a second model call |
| Repeat guard | Stops repeated identical tool calls |
| Background warm-up | Loads the model and fixed prompt prefix during application startup |
| Stable history window | Keeps prompt prefixes reusable for longer |
| Calculator prompt improvement | Encourages one expression per request |
| Optional output cap | Limits maximum generated tokens |
| CPU thread configuration | Allows CPU thread count to be adjusted |
| Fixed test settings | Prevents unit tests from depending on shell or Conda environment variables |

### 6.4 Recommended configuration

For the tested CPU-only machine:

```bat
conda env config vars set OLLAMA_MODEL=qwen3:4b-instruct-2507-q4_K_M
conda env config vars set AGENT_DIRECT_TOOL_ANSWER=true
conda env config vars set OLLAMA_TIMEOUT_SECONDS=600
```

After setting the variables:

```bat
conda deactivate
conda activate agent
```

The direct calculator answer option is enabled in this recommended configuration, but it returns the result directly rather than generating a conversational sentence.

### 6.5 Performance configuration reference

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_MODEL` | `qwen3:4b` | Ollama model name |
| `AGENT_DIRECT_TOOL_ANSWER` | `false` | Returns successful calculator results directly |
| `AGENT_WARMUP` | `true` | Enables background model warm-up |
| `HISTORY_TRIM_BLOCK` | `6` | Controls history-window movement |
| `OLLAMA_NUM_PREDICT` | `0` | Maximum generated tokens; 0 means unlimited |
| `OLLAMA_NUM_THREAD` | `0` | CPU inference thread count; 0 uses Ollama default |
| `OLLAMA_REASONING_HOLD_CHARS` | `20000` | Characters held while checking for hidden reasoning |
| `OLLAMA_KEEP_ALIVE` | `30m` | Model retention time in RAM |
| `AGENT_MAX_ITERATIONS` | `5` | Maximum model calls per request |
| `AGENT_MAX_TOOL_CALLS_PER_TURN` | `4` | Maximum tool calls per model turn |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | HTTP request timeout |

Other application settings are defined centrally in `config.py`.

### 6.6 Performance measurement

The project includes dedicated scripts for diagnosis, benchmarking, and tool-selection testing.

```bat
python scripts/diagnose_ollama.py
python scripts/tool_probe.py
python scripts/benchmark.py --label run1 --out run1.json
python scripts/benchmark.py --compare before.json after.json
```

The benchmark reports:

- Model execution time.
- Tool execution time.
- Application overhead.
- Number of model calls.
- Input and output tokens.
- Hidden reasoning tokens.

### 6.7 Limitations

- Benchmark results depend on the CPU, model build, prompt length, and generated answer length.
- The calculator guidance was tuned against a specific model and test set. Re-run tool probes and integration tests when changing the model or prompts.
- Direct tool answers return a bare result and can be unsuitable when a request is split into multiple calculations.
- Agent model turns return complete responses rather than word-by-word streaming.
- The stable history-window prompt-cache benefit was demonstrated in simulation; verify actual prompt-token reuse using benchmark results.
- Server-side Ollama options such as Flash Attention and parallelism were not tested.
- The original Qwen3 thinking build remains supported, but its hidden reasoning generation time cannot be eliminated through response filtering.

## 7. Phase 3 – Task and Reminder Management

### 7.1 Using tasks and reminders

Start the app:

```bat
streamlit run app.py
```

Use the **View** switch at the top of the sidebar to open **Chat**, **Tasks**, or **Reminders**.

Example chat requests:

```text
Add a task to buy milk tomorrow
What tasks do I have?
I bought the milk, mark it done
Remind me to call mum tomorrow at 5pm
Delete the milk task
```

For a chat-requested deletion, use the **Confirm** or **Cancel** control shown under the chat. Deletion is not performed until Confirm is clicked.

### 7.2 Supported date and time expressions

Dates and times are parsed locally by `utils/date_parser.py` using the Python standard library.

| Expression | Meaning |
|---|---|
| `2026-12-05`, `2026-12-05 14:30` | Exact date or date and time |
| `tomorrow`, `day after tomorrow`, `friday`, `next monday` | Relative day; a weekday means the next occurrence after today |
| `december 5`, `5 dec`, `5th of december`, `december 5 2027` | Calendar date; a past date without a year is interpreted as next year |
| `in 30 minutes`, `in 2 hours`, `in 3 days`, `in 2 weeks` | Relative to the current local time |
| `5pm`, `5:30pm`, `17:30`, `noon`, `midnight` | Time of day; a time alone means its next occurrence |
| `tomorrow at 5pm`, `5pm tomorrow` | Date and time combination |

Ambiguous or invalid inputs are rejected with guidance. For example, use `5pm` or `17:30` rather than `5` or `5:30`; use an unambiguous date such as `2026-12-05` rather than `12/05/2026`. Tasks may have a date without a time; reminders require both a date and a time and cannot be set in the past.

### 7.3 Reminder behaviour and limitations

- Reminders are stored in SQLite; they are **not** run by a background scheduler.
- No alert appears while Agentex is closed.
- When the app page loads or reruns, a banner lists due and overdue reminders, including reminders whose scheduled time passed while the app was closed.
- An open but idle Streamlit page does not refresh itself. Reload the page or interact with it to check for newly due reminders.
- Dates and times use local time. Time zones and recurring reminders are not supported.

### 7.4 Tool safety and behaviour

- Task and reminder tools return their results to the model for the final response (`direct_answer=False`).
- Chat-based deletion creates a pending action. Only the user's explicit Confirm click performs the deletion; Cancel leaves the item in place.
- Repeated identical `create_task` calls are protected by the existing repeat guard.
- Tasks and reminders can be referenced by number or part of the title. If multiple items match, the assistant asks the user to identify the intended item.
- Only the user's message and the final assistant response are stored as the conversation exchange. The outcome of a Confirm or Cancel action is added to the conversation.

### 7.5 Phase 3 files

New files include:

```text
utils/date_parser.py
utils/context.py
database/store_utils.py
database/task_store.py
database/reminder_store.py
database/pending_store.py
tools/_common.py
tools/pending.py
tools/task_tools.py
tools/reminder_tools.py
tools/services.py
scripts/tool_probe_tasks.py
tests/unit/test_date_parser.py
tests/unit/test_task_store.py
tests/unit/test_reminder_store.py
tests/unit/test_pending_actions.py
tests/unit/test_task_reminder_tools.py
tests/unit/test_agent_tasks.py
tests/integration/test_tasks_live.py
```

The phase also modifies `database/schema.sql`, `tools/registry.py`, `agent/graph.py`, `agent/agent.py`, `agent/prompts.py`, `app.py`, and `tests/unit/helpers.py`. The database creates the new tables if they are missing; existing data is intended to remain untouched.

### 7.6 Phase 3 verification status

During development, **263 unit tests passed**. The UI logic was smoke-tested using a mock Streamlit interface with a real SQLite database. The SQLAlchemy layer and LangGraph were stand-ins in some tests.

The following checks still need to be run in the user's local environment:

```bat
pytest -v
python scripts/tool_probe_tasks.py
pytest -m integration -v
python scripts/benchmark.py --label phase4 --out phase4.json
streamlit run app.py
```

The task/reminder live integration suite contains 8 tests. The real SQLAlchemy, LangGraph, and Streamlit stack, real UI rendering, and the local model's tool selection were **not yet verified** in the phase notes. Run the tool probe to check whether the configured model reliably selects among the 11 registered tools (calculator, task, and reminder tools).

Potential performance risk: the additional tool descriptions increase the estimated fixed prompt from about 555 to about 1,620 tokens. Compare benchmark input-token counts and latency. The 4096-token context leaves less room for long conversations; increasing `OLLAMA_NUM_CTX` may use more RAM and has not been tested.

## 8. Testing and Validation

### Unit tests

```bat
pytest -v
```

Unit tests do not require a running Ollama model.

### Integration tests

```bat
pytest -m integration -v
```

Integration tests require Ollama to be running and the configured model to be available.

### Performance tests

```bat
python scripts/diagnose_ollama.py
python scripts/tool_probe.py
python scripts/benchmark.py --label run1 --out run1.json
```

### validation results

| Test category | Result |
|---|---|
| Unit tests | 180 passed |
| Integration tests | 10 passed |
| Total | 190 passed |

The Phase 3 integration tests validate the application against the real local model stack.

### Phase 3 validation results

| Test category | Result |
|---|---|
| Unit tests during development | 263 passed |
| Task/reminder live integration tests | 8 available; not yet run locally |
| Real UI and real model tool selection | Pending local verification |

The Phase 3 unit-test count is the result reported by the phase development notes; it should not be added to the Phase 3 test count as a combined total.

## 9. Logging and Monitoring

Agentex uses centralized logging.

Log file:

```text
data/assistant.log
```

Performance metrics include:

- Model response time.
- Tool execution time.
- Application overhead.
- Model call count.
- Ollama token counts.
- Hidden reasoning detection.

The performance metrics are displayed in the Streamlit sidebar and recorded in the application log.

## 10. Troubleshooting

| Problem | Suggested action |
|---|---|
| Ollama connection refused | Start Ollama and verify `OLLAMA_BASE_URL` |
| Model not found | Run `ollama pull <model-name>` |
| Replies take several minutes | Check whether the configured model generates hidden reasoning |
| Calculator not used | Run `python scripts/tool_probe.py` |\n| Task/reminder tools are not selected correctly | Run `python scripts/tool_probe_tasks.py` and inspect the misses |\n| Reminder date/time is rejected | Use an unambiguous date and a time with am/pm or 24-hour notation, such as `5pm` or `17:30` |\n| Chat deletion does not happen | Click **Confirm** under the chat; Cancel or ignoring the prompt does not delete the item |\n| Due reminders are not visible | Reload the page or interact with the app to trigger a rerun |
| Repeated tool-call warning | Rephrase the request |
| Answer is cut short | Increase `OLLAMA_NUM_PREDICT` or set it to 0 |
| Integration test times out | Check `ollama ps`, close other applications using Ollama, and verify the request timeout |
| Insufficient RAM | Lower `OLLAMA_NUM_CTX` or use a smaller model |
| Agent fails unexpectedly | Inspect `data/assistant.log`; set `AGENT_ENABLED=false` to use Phase 1 chat behaviour |

For reasoning diagnostics:

```bat
python scripts/diagnose_ollama.py
```

## 11. Dependency Management

Install dependencies:

```bat
pip install -r requirements.txt
```

Generate the dependency lock file from the active environment:

```bat
pip freeze > requirements.lock.txt
```

The lock file records the installed package versions for reproducibility.

## 12. Future Development

The next development stages can extend Agentex with additional capabilities.

Task and reminder management is now included in Phase 3. Future planned features:

- Notes and personal information storage.
- Additional registered tools.
- Further memory and context improvements.
- More performance and resource optimizations.

New tools should integrate through the existing tool registry and preserve the agent's validated execution workflow.

## 13. Project Goal

The long-term goal of Agentex is to develop a capable personal AI assistant that operates locally, protects user data, minimizes external dependencies, and performs useful tasks through a modular agent architecture.

The project prioritizes:

- Local-first execution.
- Free and open-source technologies.
- CPU-friendly inference.
- Persistent conversational memory.
- Reliable tool execution.
- Modular and maintainable architecture.
- Measurable performance improvements.