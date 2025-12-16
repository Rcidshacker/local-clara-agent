# --- Suppress Warnings & Telemetry ---
import warnings
import os
import logging

# Disable ChromaDB telemetry BEFORE any imports
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Quiet loggers
logging.getLogger("chromadb").setLevel(logging.ERROR)
logging.getLogger("chromadb.telemetry").setLevel(logging.CRITICAL)
logging.getLogger("posthog").setLevel(logging.CRITICAL)

# --- Main Imports ---
import dspy
# 1. Configure the LLM (Ollama)
# We use 'llama3.1' as verified in your system check.
# max_tokens=2000 prevents it from cutting off long answers.
lm = dspy.LM('ollama_chat/llama3.1', api_base='http://localhost:11434', max_tokens=2000)
dspy.configure(lm=lm)

# 2. Storage Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
STORAGE_DIR = os.path.join(BASE_DIR, "storage")
CHROMA_PATH = os.path.join(STORAGE_DIR, "chroma_db")
GRAPH_PATH = os.path.join(STORAGE_DIR, "knowledge_graph.gpickle")

print(f"⚙️ Settings Loaded. Model: llama3.1")
