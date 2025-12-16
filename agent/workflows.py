# --- Warning Suppressors ---
import warnings
import os
import logging

# Suppress all noisy warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Disable ChromaDB telemetry
os.environ["ANONYMIZED_TELEMETRY"] = "False"

# Quiet down noisy loggers
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("httpx").setLevel(logging.WARNING)

# --- Main Imports ---
import dspy
from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from duckduckgo_search import DDGS
from core.retrieval import Retriever

# --- 1. DSPy Signatures ---

class QueryRewriter(dspy.Signature):
    """Rephrase the question to be standalone based on chat history."""
    chat_history = dspy.InputField()
    question = dspy.InputField()
    standalone_question = dspy.OutputField()

class RelevanceGrader(dspy.Signature):
    """Grade if the retrieved context is relevant enough to answer the question.
    Output only 'yes' or 'no'."""
    question = dspy.InputField()
    context = dspy.InputField()
    is_relevant = dspy.OutputField(desc="yes or no")

class AnswerGenerator(dspy.Signature):
    """Answer the question based on the context. If using web results, mention sources."""
    context = dspy.InputField()
    question = dspy.InputField()
    answer = dspy.OutputField()

# Init Chains
rewrite_query = dspy.ChainOfThought(QueryRewriter)
grade_relevance = dspy.ChainOfThought(RelevanceGrader)
generate_answer = dspy.ChainOfThought(AnswerGenerator)

# --- 2. State & Tools ---

class AgentState(TypedDict):
    question: str
    chat_history: List[str]
    standalone_query: str
    context: str
    answer: str
    source: str  # Tracks if answer came from 'Local' or 'Web'

retriever_tool = Retriever()

def web_search_tool(query):
    """Real-time web search using DuckDuckGo."""
    print(f"   🌍 Searching the web for: {query}")
    try:
        results = DDGS().text(query, max_results=3)
        return "\n\n".join([f"Web Source ({r['title']}): {r['body']}" for r in results])
    except Exception as e:
        return f"Web search failed: {e}"

# --- 3. The Nodes ---

def contextualize_node(state: AgentState):
    """Step 0: Fix query."""
    history = state.get("chat_history", [])
    question = state["question"]
    if history:
        history_str = "\n".join(history[-4:])
        pred = rewrite_query(chat_history=history_str, question=question)
        question = pred.standalone_question
    return {"standalone_query": question}

def retrieve_node(state: AgentState):
    """Step 1: Try Local Search."""
    print(f"   🕵️ Checking Local Library...")
    results = retriever_tool.search(state["standalone_query"])
    context_str = "\n\n".join([str(r) for r in results])
    return {"context": context_str, "source": "Local"}

def grade_node(state: AgentState):
    """Step 2: Judge the Local Results."""
    print("   ⚖️ Grading relevance...")
    
    # If context is empty, obviously fail
    if not state["context"] or len(state["context"]) < 50:
        print("      -> Context empty. Switch to Web.")
        return "web_search"

    # Use DSPy to judge
    pred = grade_relevance(question=state["standalone_query"], context=state["context"])
    is_relevant = pred.is_relevant.lower().strip()
    
    if "yes" in is_relevant:
        print("      -> Local Knowledge is Good. Proceeding.")
        return "generate"
    else:
        print("      -> Local Knowledge Insufficient. Switch to Web.")
        return "web_search"

def web_search_node(state: AgentState):
    """Step 3 (Fallback): Search the Internet."""
    query = state["standalone_query"]
    web_results = web_search_tool(query)
    return {"context": web_results, "source": "Web"}

def generate_node(state: AgentState):
    """Step 4: Answer."""
    print("   ✍️ Writing final answer...")
    pred = generate_answer(
        context=state["context"],
        question=state["question"]
    )
    # Add a footer indicating source
    final_ans = pred.answer + f"\n\n*(Source: {state['source']} Knowledge)*"
    return {"answer": final_ans}

# --- 4. The Graph ---
workflow = StateGraph(AgentState)

workflow.add_node("contextualize", contextualize_node)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate_node)

workflow.set_entry_point("contextualize")
workflow.add_edge("contextualize", "retrieve")

# Conditional Edge: After retrieve, deciding where to go
workflow.add_conditional_edges(
    "retrieve",
    grade_node,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)

workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

agent_app = workflow.compile()
