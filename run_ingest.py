import os
from core.ingest import IngestionEngine
from core.settings import DATA_DIR

def main():
    # 1. Check for PDFs
    files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pdf')]
    if not files:
        print(f"❌ No PDFs found in {DATA_DIR}. Please add a PDF file.")
        return

    # 2. Initialize Engine
    engine = IngestionEngine()

    # 3. Run Ingestion
    for file in files:
        file_path = os.path.join(DATA_DIR, file)
        engine.process_pdf(file_path)

if __name__ == "__main__":
    main()
