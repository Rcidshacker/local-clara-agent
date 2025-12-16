import dspy
import chromadb
import pickle
from core.settings import CHROMA_PATH, GRAPH_PATH

# --- 1. HyDE Signature (The Hallucinator) ---
class HyDE(dspy.Signature):
    """Write a short, hypothetical passage that answers the question.
    It doesn't need to be true, just use the right vocabulary."""
    question = dspy.InputField()
    hypothetical_answer = dspy.OutputField()

# --- 2. Query Entity Extractor (The Graph Key) ---
class QueryToEntities(dspy.Signature):
    """Extract 2-3 main keywords or entities from the question to search a graph database."""
    question = dspy.InputField()
    keywords = dspy.OutputField(desc="Comma-separated keywords, e.g., 'Quantum, Qubit, Superposition'")

# --- 3. The Retrieval Engine ---
class Retriever:
    def __init__(self):
        # Connect to Vector DB
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.chroma_client.get_collection(name="rag_memory")
        
        # Load Graph DB
        with open(GRAPH_PATH, 'rb') as f:
            self.graph = pickle.load(f)
            
        # Init DSPy modules
        self.generate_hyde = dspy.ChainOfThought(HyDE)
        self.extract_keywords = dspy.ChainOfThought(QueryToEntities)

    def search(self, query, k=3):
        print(f"🔎 Searching for: '{query}'")
        
        # A. HyDE Generation (Level 1 Tech)
        # We ask the LLM to hallucinate an answer to capture the "intent"
        pred = self.generate_hyde(question=query)
        hyde_doc = pred.hypothetical_answer
        print(f"   👻 HyDE Hallucination: {hyde_doc[:80]}...")

        # B. Vector Search (Using the HyDE doc)
        vector_results = self.collection.query(
            query_texts=[hyde_doc],
            n_results=k
        )
        
        retrieved_texts = []
        if vector_results['documents']:
            retrieved_texts = vector_results['documents'][0]
            print(f"   📚 Found {len(retrieved_texts)} chunks via Vector Search.")

        # C. Graph Search (Level 2 Tech)
        graph_context = []
        try:
            # Extract keywords "Quantum, Python"
            kw_pred = self.extract_keywords(question=query)
            keywords = [k.strip().lower() for k in kw_pred.keywords.split(',')]
            print(f"   🕸️ Graph Keywords: {keywords}")

            # Scan graph nodes for these keywords
            matches = []
            for node, data in self.graph.nodes(data=True):
                # The 'content' field holds the relationships we extracted earlier
                content = data.get('content', '').lower()
                if any(kw in content for kw in keywords):
                    matches.append(data.get('content'))
            
            # Take top 2 graph matches
            graph_context = matches[:2]
            print(f"   🕸️ Found {len(graph_context)} graph nodes connected to keywords.")
            
        except Exception as e:
            print(f"   ⚠️ Graph search failed: {e}")

        # Combine results: Graph Context first (high value), then Vector Context
        return graph_context + retrieved_texts
