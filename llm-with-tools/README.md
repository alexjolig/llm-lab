# llm-with-tools

A local chat assistant that can **use tools**, built with **LangChain** + **LangGraph**
on top of Ollama (`llama3.1:8b`, which supports tool calling).

| Tool | What it does |
|---|---|
| `search_confluence_pages` | Searches the Confluence pages indexed by [`rag-confluence`](../rag-confluence/README.md) |
| `search_pdf_documents` | Searches the PDFs indexed by [`rag-pdf`](../rag-pdf/README.md) |
| `get_current_datetime` | Returns the current date, time, weekday and timezone |
| `add_numbers` | Returns `a + b` |

The model decides for each question whether to call a tool (or several, one after another).
The document tools return the most relevant passages with their sources (file + page, or
page title + link), and the model writes the answer from them.

## How it works

### 1. Startup: what `main()` builds
`chat.py` → `main()` calls `build_agent(settings)` once. It creates everything the agent
needs and wires it into a LangGraph graph:

```mermaid
flowchart TD
    main["chat.py: main()"] --> build_agent["graph.py: build_agent(settings)"]

    build_agent --> llm["ChatOllama<br/>(chat_model, e.g. llama3.1:8b)"]
    build_agent --> emb["OllamaClient<br/>(embedding_model, from shared-tools)"]
    emb --> kb_pdf["KnowledgeBase 'PDF'<br/>VectorStore on ../rag-pdf/chroma_db"]
    emb --> kb_conf["KnowledgeBase 'Confluence'<br/>VectorStore on ../rag-confluence/chroma_db"]

    kb_pdf --> make_tools["tools.py: make_tools(...)"]
    kb_conf --> make_tools
    make_tools --> t1["search_confluence_pages"]
    make_tools --> t2["search_pdf_documents"]
    make_tools --> t3["get_current_datetime"]
    make_tools --> t4["add_numbers"]

    llm --> build_graph["graph.py: build_graph(llm, tools, system_prompt, history_turns, InMemorySaver)"]
    t1 --> build_graph
    t2 --> build_graph
    t3 --> build_graph
    t4 --> build_graph
    build_graph --> graph["compiled graph<br/>START → agent ⇄ tools → END"]
```

### 2. Each question: which method calls which, and when
```mermaid
flowchart TD
    input["main(): input('You: ')"] --> cmd{"What was typed?"}
    cmd -- "Ctrl+D / Ctrl+C / exit / quit" --> stop(["exit program"])
    cmd -- "empty line" --> input
    cmd -- "clear" --> newthread["new thread_id<br/>(empty history)"] --> input
    cmd -- "a question" --> ask["ask(agent, question, thread_id)"]

    ask --> stream["agent.stream(...)<br/>checkpointer loads this thread's history"]
    stream --> call_model["agent node: call_model(state)<br/>system prompt + recent_turns(...)<br/>→ llm_with_tools.invoke(...)"]
    call_model --> cond{"tools_condition:<br/>does the AI message<br/>have tool_calls?"}

    cond -- "yes" --> printcalls["ask() prints '[tool] name(args)'<br/>(if show_tool_calls)"]
    printcalls --> toolnode["tools node: ToolNode<br/>runs every requested tool"]
    toolnode --> which{"Which tool?"}

    which -- "search_pdf_documents /<br/>search_confluence_pages" --> retrieve["KnowledgeBase.retrieve(question)"]
    which -- "get_current_datetime" --> now["now(timezone)<br/>→ '2026-12-01T10:15:00+01:00 (Tuesday, CET)'"]
    which -- "add_numbers" --> add["a + b"]

    retrieve --> exists{"Index exists<br/>and not empty?"}
    exists -- "no" --> hint["return 'index is empty or missing'<br/>+ ingest hint"]
    exists -- "yes" --> model_ok{"Built with the same<br/>embedding model?"}
    model_ok -- "no" --> err["return 'can't be searched' + reason"]
    model_ok -- "yes" --> search["VectorStore.search()<br/>embed question → nearest top_k chunks<br/>→ '[source label]' + text"]

    hint --> toolmsg["result appended as ToolMessage"]
    err --> toolmsg
    search --> toolmsg
    now --> toolmsg
    add --> toolmsg
    toolmsg --> call_model

    cond -- "no: it's the final answer" --> answer["ask() returns message.content"]
    answer --> printans["main(): print 'Assistant: ...'"] --> input

    stream -. "more than recursion_limit steps<br/>(GraphRecursionError)" .-> sorry["main(): print 'couldn't finish<br/>within the step limit'"] --> input
```

In words:
- **`agent` node (`call_model`):** sends the system prompt and the recent conversation to
  `ChatOllama`, with the tools bound (`bind_tools`). The model either answers in text or
  replies with one or more tool calls.
- **`tools_condition`:** if the model's message has tool calls, go to `tools`; otherwise
  the message is the final answer and the graph ends.
- **`tools` node (`ToolNode`):** runs each requested tool and appends its result as a
  `ToolMessage`. If a tool raises (e.g. `add_numbers(a="two")`), the error goes back to the
  model as the result instead of crashing. Then control returns to the `agent` node, which
  sees the results and can answer or call more tools.
- **Memory:** an `InMemorySaver` checkpointer keeps each conversation (`thread_id`), so
  follow-up questions work; `recent_turns()` sends only the last `chat_history_turns`
  turns to the model. `clear` switches to a new thread.
- **Safety limit:** `recursion_limit` caps the steps per question, so a model that keeps
  calling tools can't loop forever.

### Printing the graph
LangGraph can describe the compiled graph itself (its nodes and edges, not the Python
calls inside them):
```bash
uv run python chat.py --graph
```
This prints Mermaid text and exits; it doesn't need Ollama running. Paste the output into
https://mermaid.live (or a ```` ```mermaid ```` block in Markdown) to see it drawn. Dotted
arrows are the conditional edges chosen by `tools_condition`, solid ones are fixed edges.

The document tools don't index anything: they open the existing ChromaDB indexes
read-only and search them through `shared-tools` (same embedding model and query prefix as
the RAG services, so results match theirs).

## Setup
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text

# Build the indexes the document tools search (once, and whenever documents change)
(cd ../rag-pdf && uv sync && uv run python ingest.py)
(cd ../rag-confluence && uv sync && uv run python ingest.py)   # needs its .env

uv sync
uv run python chat.py
```
```
You: What is 1234.5 plus 765.5?
  [tool] add_numbers(a='1234.5', b='765.5')
Assistant: The result of 1234.5 plus 765.5 is 2000.

You: How long is a football match?
  [tool] search_pdf_documents(question='How long is a football match?')
Assistant: A football match consists of two equal halves, usually of 45 minutes each.
```
Type `clear` to start a new conversation, `exit` to quit. If an index is missing, the tool
tells the model, and the answer explains how to build it.

## Configuration
All settings are in `config.py` and can be overridden with `LLM_TOOLS_*` environment
variables or a `.env` file (see `.env.example`). Worth knowing:
- `LLM_TOOLS_PDF_TOOL_DESCRIPTION` / `LLM_TOOLS_CONFLUENCE_TOOL_DESCRIPTION`: the model picks
  tools from these descriptions, so say what your documents are about.
- `LLM_TOOLS_TIMEZONE`: IANA timezone for the date/time tool (default: system local time).
- `LLM_TOOLS_EMBEDDING_MODEL`: must match the model used to build the indexes.

Small models are sensitive to prompting: in testing, a long system prompt listing every
tool made `llama3.1:8b` pass truncated numbers to `add_numbers`, so the system prompt stays
short and the tool and argument descriptions do the routing.

## Tests
```bash
uv run pytest
```
No Ollama server needed: the chat model is replaced by a scripted fake, and the
knowledge bases use a temporary ChromaDB with fake embeddings.

## Layout
- `config.py`: settings (extends `shared_tools.settings.BaseRagSettings`)
- `chat.py`: interactive loop; prints tool calls as they happen
- `agent/graph.py`: the LangGraph agent and its wiring
- `agent/tools.py`: the four tools
- `agent/knowledge.py`: read-only search over the rag-* indexes
