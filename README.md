# LangGraph Research Assistant

A small research agent built with LangGraph. You give it a topic, it queries two tools and answers with numbered sources. It remembers the conversation, so you can ask for "sources" afterwards and it won't search again.

## How it works

START -> planner -> researcher -> responder -> END

- **planner**: reads the message and picks a route. A new topic goes to the researcher. A follow-up such as "sources" skips it and goes straight to the responder, which reuses the saved results (this is the conditional edge).
- **researcher**: calls both tools. Each call has its own try/except, so one failing tool doesn't block the other.
- **responder**: builds the answer with numbered sources, plus a Warnings block if a tool failed.

Tools:

- `web_search`: simulated search over a small built-in dataset. It raises a `ConnectionError` when the query contains "offline", which is how I show the error case.
- `document_retrieval`: reads `documents.json`.

State is an `AgentState` (messages, topic, results, errors, route), saved by `InMemorySaver` under a fixed `thread_id`. It's gone as soon as you quit the program.

## Setup

Python 3.10 or newer (tested on 3.14).

```
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
python main.py
```

Type `exit` to quit.

## Try it

```
You: Tell me about langgraph
You: sources
You: langgraph python offline
```

The first question returns two results with sources. The second reuses them, no new search. The third makes `web_search` fail: the answer still comes from `document_retrieval`, with a warning.

## Limits

- I made the planner rule-based instead of using an LLM, so it runs offline with no API key. The price is that only exact follow-ups like "sources" are understood.
- Tools match on keywords, and the sample data only covers "langgraph" and "python". Ask about anything else and you'll get "no information found".
