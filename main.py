from typing import Literal
from pathlib import Path
import json

from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage, AIMessage
from langchain.tools import tool


# data the agent keeps in its state between nodes and turns
class AgentState(MessagesState):
    topic: str
    results: list[dict[str, str]]
    errors: list[str]
    route: Literal["research", "respond"]


# sample data used by the simulated web search
WEB_DATA = {
    "langgraph": {
        "title": "LangGraph Graph API",
        "content": "LangGraph builds stateful workflows using nodes and edges.",
        "source": "https://docs.langchain.com/oss/python/langgraph/graph-api"
    },
    "python": {
        "title": "Python Tutorial",
        "content": "Python is a high-level programming language.",
        "source": "https://docs.python.org/3/tutorial/"
    }
}


@tool
def web_search(query: str) -> list[dict[str, str]]:
    """Simulate a web search for a research topic."""

    if "offline" in query.lower():
        raise ConnectionError("web search is unavailable.")

    return [
        document
        for keyword, document in WEB_DATA.items()
        if keyword in query.lower()
    ]


@tool
def document_retrieval(query: str) -> list[dict[str, str]]:
    """Retrieve relevant documents from a local JSON file."""

    path = Path(__file__).with_name("documents.json")

    with path.open(encoding="utf-8") as file:
        documents = json.load(file)

    return [
        document
        for document in documents
        if document["topic"] in query.lower()
    ]


# the three nodes of the workflow

# 1. Planner
def planner(state: AgentState):
    question = state["messages"][-1].content.strip()
    normalized = question.lower().rstrip("?!.,").strip()

    follow_ups = [
        "sources",
        "what are your sources",
        "quelles sont tes sources"
    ]

    if normalized in follow_ups and state.get("topic"):
        return {"route": "respond"}

    return {
        "topic": question,
        "results": [],
        "errors": [],
        "route": "research"
    }


# 2. Researcher
def researcher(state: AgentState):
    topic = state["topic"]
    results = []
    errors = []

    tools = [web_search, document_retrieval]

    for current_tool in tools:
        try:
            output = current_tool.invoke({"query": topic})
            results.extend(output)

        except (ConnectionError, OSError, ValueError) as error:
            errors.append(f"{current_tool.name}: {error}")

    return {
        "results": results,
        "errors": errors
    }


# 3. Responder
def responder(state: AgentState):
    results = state.get("results", [])
    errors = state.get("errors", [])

    if not results:
        answer = "no information found for this topic."

    elif state["route"] == "respond":
        answer = f"Sources for {state['topic']}:\n"

        for i, result in enumerate(results, start=1):
            answer += f"\n[{i}] {result['source']}"

    else:
        answer = f"Research results for {state['topic']}:\n"

        for i, result in enumerate(results, start=1):
            answer += f"\n{result['content']} [{i}]"

        answer += "\n\nSources:\n"

        for i, result in enumerate(results, start=1):
            answer += f"\n[{i}] {result['source']}"

    if errors:
        answer += "\n\nWarnings:\n" + "\n".join(errors)

    return {"messages": [AIMessage(content=answer)]}


# routing function used by the conditional edge

def choose_route(state: AgentState) -> Literal["research", "respond"]:
    return state["route"]


builder = StateGraph(AgentState)

builder.add_node("planner", planner)
builder.add_node("researcher", researcher)
builder.add_node("responder", responder)

builder.add_edge(START, "planner")

builder.add_conditional_edges(
    "planner",
    choose_route,
    {
        "research": "researcher",
        "respond": "responder"
    }
)

builder.add_edge("researcher", "responder")
builder.add_edge("responder", END)

memory = InMemorySaver()

graph = builder.compile(checkpointer=memory)

config = {
    "configurable": {
        "thread_id": "research-session-1"
    }
}


def main():
    print("Research Agent")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("You: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        result = graph.invoke(
            {"messages": [HumanMessage(content=question)]},
            config=config
        )

        print(f"\nAgent: {result['messages'][-1].content}\n")




if __name__ == "__main__":
    main()