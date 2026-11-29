# Agentex – Local-First Personal AI Assistant

A local-first personal AI assistant built with Python, Streamlit, Ollama, LangChain, LangGraph, and SQLite.

Designed and optimized for a **CPU-only Windows machine with 16 GB RAM**. Agentex runs locally without paid API services or external AI API keys.

**Current status: Phase 3 – Performance Optimization completed.**

## Project Overview

Agentex is being developed in phases, with each phase extending the capabilities of the previous one.

| Phase | Description | Status |
|---|---|---|
| Phase 1 | Basic AI chat, conversation management, and SQLite persistence | Completed |
| Phase 2 | LangGraph agent workflow and calculator tool integration | Completed |
| Phase 3 | CPU inference optimization, performance metrics, benchmarking, and faster tool execution | Completed |
| Future | Tasks, reminders, notes, and additional assistant tools | Planned |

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

### Phase 3 – Performance Optimization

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

## 6. Phase 3 – Performance Optimization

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

## 7. Testing and Validation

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

### Phase 3 validation results

| Test category | Result |
|---|---|
| Unit tests | 180 passed |
| Integration tests | 10 passed |
| Total | 190 passed |

The integration tests validate the application against the real local model stack.

## 8. Logging and Monitoring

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

## 9. Troubleshooting

| Problem | Suggested action |
|---|---|
| Ollama connection refused | Start Ollama and verify `OLLAMA_BASE_URL` |
| Model not found | Run `ollama pull <model-name>` |
| Replies take several minutes | Check whether the configured model generates hidden reasoning |
| Calculator not used | Run `python scripts/tool_probe.py` |
| Repeated tool-call warning | Rephrase the request |
| Answer is cut short | Increase `OLLAMA_NUM_PREDICT` or set it to 0 |
| Integration test times out | Check `ollama ps`, close other applications using Ollama, and verify the request timeout |
| Insufficient RAM | Lower `OLLAMA_NUM_CTX` or use a smaller model |
| Agent fails unexpectedly | Inspect `data/assistant.log`; set `AGENT_ENABLED=false` to use Phase 1 chat behaviour |

For reasoning diagnostics:

```bat
python scripts/diagnose_ollama.py
```

## 10. Dependency Management

Install dependencies:

```bat
pip install -r requirements.txt
```

Generate the dependency lock file from the active environment:

```bat
pip freeze > requirements.lock.txt
```

The lock file records the installed package versions for reproducibility.

## 11. Future Development

The next development stages can extend Agentex with additional capabilities.

Planned features:

- Task management.
- Reminders and notifications.
- Notes and personal information storage.
- Additional registered tools.
- Further memory and context improvements.
- More performance and resource optimizations.

New tools should integrate through the existing tool registry and preserve the agent's validated execution workflow.

## 12. Project Goal

The long-term goal of Agentex is to develop a capable personal AI assistant that operates locally, protects user data, minimizes external dependencies, and performs useful tasks through a modular agent architecture.

The project prioritizes:

- Local-first execution.
- Free and open-source technologies.
- CPU-friendly inference.
- Persistent conversational memory.
- Reliable tool execution.
- Modular and maintainable architecture.
- Measurable performance improvements.