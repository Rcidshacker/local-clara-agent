import os
import uuid
import dspy
import chromadb
import networkx as nx
import pickle  # <--- CHANGED: Standard pickle instead of nx.gpickle
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from core.settings import CHROMA_PATH, GRAPH_PATH

# --- 1. The DSPy "Smart Extractor" ---
class EntityExtractor(dspy.Signature):
    """Analyze the text and extract key entities and their relationships.
    Output a list of tuples in the format: (Subject, Relation, Object).
    """
    text_chunk = dspy.InputField(desc="A section of text from a document")
    relationships = dspy.OutputField(desc="List of (Subject, Relation, Object) tuples")

extractor = dspy.ChainOfThought(EntityExtractor)

# --- 2. The Ingestion Class ---
class IngestionEngine:
    def __init__(self):
        # Initialize Vector DB
        self.chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        self.collection = self.chroma_client.get_or_create_collection(name="rag_memory")
        
        # Initialize Graph DB
        if os.path.exists(GRAPH_PATH):
            print(f"   🔄 Loading existing graph from {GRAPH_PATH}...")
            with open(GRAPH_PATH, 'rb') as f:
                self.graph = pickle.load(f)
        else:
            self.graph = nx.Graph()

    def process_pdf(self, pdf_path):
        print(f"📄 Processing: {os.path.basename(pdf_path)}")
        
        try:
            reader = PdfReader(pdf_path)
            text = "".join([page.extract_text() for page in reader.pages if page.extract_text()])
        except Exception as e:
            print(f"❌ Error reading PDF: {e}")
            return

        # Chunk Text
        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
        chunks = splitter.split_text(text)
        
        print(f"🧩 Split into {len(chunks)} chunks. Starting ingestion...")

        for i, chunk in enumerate(chunks):
            chunk_id = str(uuid.uuid4())
            
            # 1. VECTOR STORE
            self.collection.add(
                documents=[chunk],
                ids=[chunk_id],
                metadatas=[{"source": os.path.basename(pdf_path)}]
            )
            
            # 2. GRAPH STORE (Every 3rd chunk to save time)
            if i % 3 == 0: 
                print(f"   🕸️ Extracting graph data from chunk {i}...")
                try:
                    prediction = extractor(text_chunk=chunk)
                    # Heuristic to create a text label for the node
                    relation_str = str(prediction.relationships)
                    
                    # Create a node for this chunk's knowledge
                    node_id = f"Knowledge_{i}"
                    self.graph.add_node(node_id, content=relation_str)
                    
                    # Link it to the Document Name
                    doc_name = os.path.basename(pdf_path)
                    self.graph.add_edge(doc_name, node_id, relation="contains_knowledge")
                    
                    print(f"      -> Linked {node_id} to {doc_name}")
                except Exception as e:
                    print(f"      ⚠️ Graph extraction skipped for chunk {i}")

        # Save Graph safely
        with open(GRAPH_PATH, 'wb') as f:
            pickle.dump(self.graph, f)
        print(f"✅ Ingestion Complete! Graph saved to {GRAPH_PATH}")
