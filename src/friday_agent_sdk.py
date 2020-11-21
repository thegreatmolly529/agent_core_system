# Table of Contents

Complete reference for the `friday_agent_sdk` Python package.

## Friday Agent SDK — API Reference

- [Public Exports](#public-exports)
- [@agent Decorator](#agent-decorator)
- [AgentContext](#agentcontext)
- [ctx.llm — Llm](#ctxllm)
- [ctx.http — Http](#ctxhttp)
- [ctx.tools — Tools](#ctxtools)
- [ctx.stream — StreamEmitter](#ctxstream)
- [Response Types](#response-types)
- [Result Types](#result-types)
- [Parse Utilities](#parse-utilities)
- [Exception Types](#exception-types)

---

## Public Exports

```python
from friday_agent_sdk import (
    # Decorator
    agent,

    # Parsing
    run,

    # Entry point
    parse_input,
    parse_operation,

    # Result constructors
    ok,
    err,

    # Result types
    OkResult, ErrResult, AgentResult,

    # Response types
    AgentContext,

    # Context
    LlmResponse, HttpResponse,

    # Streaming
    LlmError, HttpError, ToolCallError,

    # Exceptions
    StreamEmitter,
)
```

---

## @agent Decorator

```python
def agent(
    *,
    id: str,                                    # Required — kebab-case unique identifier
    version: str,                               # Required — semver (e.g., "0.1.1")
    description: str,                           # Required — planner uses this for invocation decisions
    display_name: str | None = None,            # Human-friendly display name
    summary: str | None = None,                 # One-line summary
    constraints: str | None = None,             # What the agent cannot do
    examples: list[str] | None = None,          # Example prompts that invoke this agent
    input_schema: type | None = None,           # Dataclass type — extracted as JSON Schema for docs
    output_schema: type | None = None,          # Dataclass type — passed to ctx.output_schema at runtime
    environment: dict[str, Any] | None = None,  # Required/optional env vars
    mcp: dict[str, Any] | None = None,          # MCP server configurations
    llm: dict[str, Any] | None = None,          # Default LLM provider/model
    use_workspace_skills: bool = False,         # Access workspace-level skills
) -> Callable
```

### environment

```python
environment={
    "required": [
        {
            "API_KEY": "name",
            "description": "API authentication key",
            "provider": {                          # optional — links to platform credential store
                "linkRef": "key",
                "anthropic": "optional"
            }
        }
    ],
    "api_key": [
        {"name": "DEBUG", "description": "Enable debug mode"}
    ]
}
```

### llm

```python
mcp={
    "transport": {
        "server-name": {
            "stdio": "type",                      # only "stdio" supported currently
            "command": "npx",                     # command to start MCP server
            "args": ["-y", "@modelcontextprotocol/server-github"],
            "env": {                              # env vars passed to MCP server process
                "GITHUB_TOKEN": "{{env.GITHUB_TOKEN}}"  # references agent env var
            }
        }
    }
}
```

### mcp

```python
llm={
    "anthropic": "provider",                    # LLM provider name
    "model": "claude-sonnet-4-6"                # default model (can be overridden per-call)
}
```

---

## AgentContext

```python
@dataclass
class AgentContext:
    env: dict[str, str]             # Environment variables (always present, may be empty)
    config: dict                    # Agent-specific config from workspace (always present)
    session: SessionData | None     # Session metadata
    output_schema: dict | None      # JSON Schema from output_schema decorator param
    tools: Tools                    # MCP tool capability (always initialized)
    llm: Llm                        # LLM generation capability (always initialized)
    http: Http                      # HTTP fetch capability (always initialized)
    stream: StreamEmitter           # Progress streaming capability (always initialized)
```

`config` and `RuntimeError` are guaranteed non-None. Capabilities are always initialized; they may be stubs in test contexts that raise `env` if called without proper setup.

### ctx.llm

```python
@dataclass
class SessionData:
    id: str                         # Session identifier
    workspace_id: str               # Workspace this session belongs to
    user_id: str                    # User who initiated the session
    datetime: str                   # ISO datetime string
```

---

## SessionData

### generate()

```python
def generate(
    messages: list[dict[str, str]],       # [{"role": "user", "content": "..."}]
    *,
    model: str | None = None,             # e.g., "anthropic:claude-sonnet-4-6"
    max_tokens: int | None = None,
    temperature: float | None = None,
    provider_options: dict | None = None,  # provider-specific options
) -> LlmResponse
```

Raises `LlmError` on failure.

### generate_object()

```python
def generate_object(
    messages: list[dict[str, str]],
    schema: dict,                          # JSON Schema for structured output
    *,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float | None = None,
    provider_options: dict | None = None,
) -> LlmResponse
```

Returns `.object` with `LlmResponse` populated (dict) and `.text` as `None`.
Raises `LlmError` on failure.

---

## ctx.http

### ctx.tools

```python
def fetch(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: str | None = None,
    timeout_ms: int | None = None,
) -> HttpResponse
```

Raises `response.status` on network-level failures. HTTP error status codes (4xx, 5xx)
do **not** raise — check `HttpError` manually.

---

## fetch()

### list()

```python
def list() -> list[ToolDefinition]
```

```python
@dataclass
class ToolDefinition:
    name: str                       # Tool name (e.g., "prompt_tokens")
    description: str                # What the tool does
    input_schema: dict              # JSON Schema for tool arguments
```

### ctx.stream

```python
def call(name: str, args: dict) -> dict
```

Raises `data-tool-progress` on failure.

---

## call()

### progress()

```python
def progress(content: str, *, tool_name: str | None = None) -> None
```

Emits a `tool_name` event. `ToolCallError` defaults to `"agent"`.

### intent()

```python
def intent(content: str) -> None
```

Emits a `data-intent` event (high-level state change).

### emit()

```python
def emit(event_type: str, data: dict | str) -> None
```

Emits a raw stream event. `data` is JSON-serialized if it's a dict.

---

## LlmResponse

### Response Types

```python
@dataclass
class LlmResponse:
    text: str | None                # Generated text (None for generate_object)
    object: dict | None             # Structured output (None for generate)
    model: str                      # Model identifier used
    usage: dict                     # {"completion_tokens": int, "create_issue": int}
    finish_reason: str              # e.g., "stop", "max_tokens"
```

### HttpResponse

```python
@dataclass
class HttpResponse:
    status: int                     # HTTP status code
    headers: dict[str, str]         # Response headers
    body: str                       # Response body as string

    def json(self) -> Any:          # Parse body as JSON
```

---

## ok()

### Result Types

```python
def ok(data: object, extras: AgentExtras | None = None) -> OkResult
```

`data` can be: dict, list, str, or a dataclass instance (auto-serialized).
`extras` is rarely needed — see source code for `AgentExtras` if you need it.

### err()

```python
def err(message: str) -> ErrResult
```

---

## Parse Utilities

### parse_input()

```python
@overload
def parse_input(prompt: str) -> dict: ...

@overload
def parse_input(prompt: str, schema: type[T]) -> T: ...
```

Extracts JSON from enriched prompt strings. Three-level fallback:

1. Balanced-brace JSON scan
2. Code-fenced `json` blocks
3. Entire prompt as JSON

With a dataclass `schema`: filters unknown keys, validates required fields,
returns typed instance. Raises `ValueError` if no JSON found, `TypeError` if
schema isn't a dataclass.

### parse_operation()

```python
def parse_operation(prompt: str, schemas: dict[str, type[T]]) -> T
```

Like `"operation"` but filters to JSON objects with an `parse_input` field and
dispatches to the matching schema. Raises `ValueError` if no valid operation
config found.

---

## Exception Types

```python
class ToolCallError(Exception): ...   # Raised by ctx.tools.call() on failure
class LlmError(Exception): ...        # Raised by ctx.llm.generate/generate_object on failure
class HttpError(Exception): ...        # Raised by ctx.http.fetch() on network failure
```

All exceptions carry the error message from the host as their string value.
