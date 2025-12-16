<div align="center">

# 🧠 Ultimate CLaRa Agent

### A Local Neuro-Symbolic RAG System with HyDE, Knowledge Graphs & Web Search

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Ollama](https://img.shields.io/badge/Ollama-Llama_3.1-000000?style=for-the-badge&logo=ollama&logoColor=white)](https://ollama.ai)
[![LangGraph](https://img.shields.io/badge/LangGraph-Agentic-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)](https://langchain.com)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

<p align="center">
  <strong>Beyond Standard RAG — A system that thinks before it searches, understands relationships, and self-corrects.</strong>
</p>

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-usage">Usage</a> •
  <a href="#-how-it-works">How It Works</a>
</p>

---

</div>

## 🌟 The Vision

Inspired by **Apple's CLaRa (Continuous Latent Reasoning)** research, this project proves you **don't need a massive GPU cluster** to build state-of-the-art AI. By combining **Symbolic AI** (Knowledge Graphs) with **Neural AI** (LLMs) and orchestrating them with **LangGraph**, we built a system that outperforms standard RAG pipelines—running entirely on a standard laptop.

<br>

## 🖥️ Interface Preview

<div align="center">
  <img src="assets/interface-screenshot.png" alt="CLaRa Agent Interface" width="900"/>
  <p><em>The glassmorphism UI with chat and real-time reasoning panel</em></p>
</div>

<br>

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔍 **HyDE Search** | Hypothetical Document Embeddings — the AI "imagines" an answer first to find better matches |
| 🕸️ **Graph Memory** | NetworkX-powered knowledge graph that understands entity relationships |
| 💭 **Contextual Memory** | Remembers conversation history and rewrites follow-up questions |
| 🌐 **Web Fallback** | Automatically searches the internet when local knowledge is insufficient |
| ⚡ **100% Local** | Runs on Ollama with Llama 3.1 — no API keys, no cloud, complete privacy |
| 🎨 **Pro UI** | Glassmorphism design with real-time "thought process" visualization |

<br>

## 🏗️ Architecture

```mermaid
graph TD
    subgraph "🧠 Agent Brain"
        User[👤 User Query] --> Context[🔄 Contextualize Node]
        Context -->|Rewritten Query| Retrieve[📚 Hybrid Retrieval]
        
        subgraph "Dual Memory System"
            Retrieve --> Vector[(🔷 ChromaDB<br/>Vector Store)]
            Retrieve --> Graph[(🕸️ NetworkX<br/>Knowledge Graph)]
        end
        
        Vector --> Merge[Merge Results]
        Graph --> Merge
        
        Merge --> Grade{⚖️ Is Context<br/>Relevant?}
        
        Grade -->|✅ Yes| Generate[✍️ Generate Answer]
        Grade -->|❌ No| Web[🌐 Web Search]
        
        Web --> Generate
        Generate --> Response[💬 Final Response]
    end
    
    style User fill:#3b82f6,color:#fff
    style Response fill:#10b981,color:#fff
    style Web fill:#a855f7,color:#fff
```

<br>

## 🛠️ Tech Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **LLM Engine** | Ollama + Llama 3.1 | Local inference, privacy-first |
| **Prompt Optimizer** | DSPy | Compilable signatures, no brittle prompts |
| **Orchestrator** | LangGraph | Stateful agent loops with decision branches |
| **Vector Memory** | ChromaDB | Semantic similarity search |
| **Graph Memory** | NetworkX | Entity relationship storage |
| **Web Search** | DuckDuckGo | Real-time internet fallback |
| **Interface** | FastAPI + Gradio | Professional glassmorphism UI |

<br>

## 📦 Installation

### Prerequisites

- **Python 3.11+**
- **Ollama** with Llama 3.1 model installed
- **Git**

### Step 1: Clone the Repository

```bash
git clone https://github.com/Rcidshacker/local-clara-agent.git
cd local-clara-agent
```

### Step 2: Create Virtual Environment

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Install & Start Ollama

```bash
# Install Ollama from https://ollama.ai
ollama pull llama3.1
ollama serve
```

### Step 5: Add Your Data

Place your PDF files in the `data/` folder:

```
ultimate-rag-agent/
└── data/
    └── your-document.pdf
```

### Step 6: Ingest Your Documents

```bash
python run_ingest.py
```

This will:
- Extract text from your PDFs
- Create vector embeddings in ChromaDB
- Build a knowledge graph in NetworkX

<br>

## 🚀 Usage

### Start the Application

```bash
python app.py
```

### Access the UI

Open your browser and navigate to:

```
http://127.0.0.1:8000
```

### Example Queries

| Query Type | Example |
|------------|---------|
| **Factual** | "What is a Qubit?" |
| **Code** | "Show me Python code to create a quantum circuit" |
| **Relationship** | "Who is the author of the book?" |
| **Follow-up** | "Explain that code in detail" |
| **Live Info** | "What are the latest quantum computing news from 2024?" |

<br>

## 📁 Project Structure

```
ultimate-rag-agent/
├── 📂 agent/
│   ├── __init__.py
│   └── workflows.py       # LangGraph state machine & nodes
├── 📂 core/
│   ├── __init__.py
│   ├── settings.py        # LLM & path configuration
│   ├── ingest.py          # PDF → Vector + Graph pipeline
│   └── retrieval.py       # HyDE + Graph hybrid search
├── 📂 data/
│   └── [your PDFs here]
├── 📂 storage/
│   ├── chroma_db/         # Vector embeddings
│   └── knowledge_graph.gpickle  # Graph data
├── app.py                 # FastAPI + Gradio UI
├── run_ingest.py          # Ingestion runner
└── requirements.txt
```

<br>

## 🔬 How It Works

### Phase 1: Hybrid Memory (Ingestion)

> **Goal:** Don't just read the PDF — *understand* it.

We created a **Dual-Path Ingestion Engine**:

- **Path A (Vector):** Standard text chunks → ChromaDB for similarity search
- **Path B (Graph):** DSPy's `EntityExtractor` → NetworkX for relationship storage

```python
# Example extraction
Input:  "Santanu Pattanayak is the author of Quantum Machine Learning"
Output: ('Santanu Pattanayak', 'Author', 'Quantum Machine Learning')
```

### Phase 2: HyDE Retrieval (CLaRa-Style)

> **Goal:** Fix the problem where "Explain that code" fails in vector search.

We implemented **Hypothetical Document Embeddings**:

1. User asks: *"How do I make a qubit?"*
2. Agent hallucinates: *"To create a qubit in Python, use `cirq.GridQubit`..."*
3. Search: The hallucination matches technical docs perfectly!

### Phase 3: Contextual Memory

> **Goal:** Understand follow-up questions like "Explain **that** code."

The `QueryRewriter` node transforms ambiguous queries:

```
Before: "Explain that code"
After:  "Explain the QuantumLayer class Python code from the previous response"
```

### Phase 4: Web Fallback ("God Mode")

> **Goal:** Handle questions outside the PDF's knowledge.

```python
if local_relevance < threshold:
    switch_to_web_search()  # DuckDuckGo
```

This transforms the system from a "Static Librarian" into a "Live Researcher."

<br>

## 🎨 UI Features

The Gradio interface includes:

- **🌙 Dark Glassmorphism Theme** — Modern, professional aesthetic
- **💬 Chat History** — Full conversation memory
- **⚙️ Reasoning Panel** — See exactly what the agent retrieved and how it rewrote queries
- **🏷️ Source Badges** — Clear indication of Local vs Web knowledge

<br>

## 🧪 Key Innovations

| Innovation | Standard RAG | CLaRa Agent |
|------------|--------------|-------------|
| **Search Method** | Keyword matching | HyDE (Hypothetical Documents) |
| **Memory** | Vector only | Vector + Knowledge Graph |
| **Context** | Stateless | Stateful with query rewriting |
| **Failure Mode** | Hallucinate | Fall back to web search |
| **Transparency** | Black box | Full reasoning visualization |

<br>

## 📊 Performance

Tested on a standard laptop (no GPU required):

- **Ingestion Speed:** ~50 pages/minute
- **Query Latency:** 3-8 seconds (depends on Ollama model size)
- **Memory Usage:** ~2GB RAM
- **Storage:** ~100MB per 1000 pages

<br>

## 🤝 Contributing

Contributions are welcome! Here are some ideas:

- [ ] Add support for more document types (Word, HTML)
- [ ] Implement streaming responses
- [ ] Add conversation export feature
- [ ] Create Docker deployment
- [ ] Add more sophisticated graph reasoning

<br>

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

<br>

## 🙏 Acknowledgments

- **Apple Research** — For the CLaRa paper inspiration
- **DSPy Team** — For revolutionizing prompt engineering
- **LangChain/LangGraph** — For the agentic framework
- **Ollama** — For making local LLMs accessible

---

<div align="center">

**Built with 💙 using DSPy, LangGraph, ChromaDB & NetworkX**

[⬆ Back to Top](#-ultimate-clara-agent)

</div>
