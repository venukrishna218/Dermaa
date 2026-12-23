import os
from typing import List
try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings


from langchain_community.vectorstores import Chroma

CHROMA_PERSIST_DIR = os.path.join("storage", "chroma_db")

class ClinicalRAGRetriever:
    """
    Connects to the persistent ChromaDB clinical guidelines store
    and retrieves top evidence chunks for differential diagnosis reasoning.
    """
    def __init__(self, persist_dir: str = CHROMA_PERSIST_DIR):
        if not os.path.exists(persist_dir):
            raise FileNotFoundError(
                f"ChromaDB not found at '{persist_dir}'. "
                f"Ensure you ran the database seeding script (seed_production_rag.py) first."
            )
        
        # Must match the embedding model used during seeding
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        
        self.vector_store = Chroma(
            persist_directory=persist_dir,
            embedding_function=self.embeddings
        )

    def retrieve_clinical_evidence(self, query: str, top_k: int = 2) -> str:
        """
        Queries ChromaDB and formats top-k retrieved guidelines into a readable evidence block.
        """
        results = self.vector_store.similarity_search(query, k=top_k)
        if not results:
            return "No specific clinical guideline passage retrieved. Fallback to general dermatological practice."

        evidence_blocks = []
        for idx, doc in enumerate(results, start=1):
            super_cat = doc.metadata.get("super_category", "Clinical Guideline")
            covered = doc.metadata.get("covered_diseases", "Dermatology Standard")
            
            # Format cleanly for the LLM
            evidence_blocks.append(
                f"[Evidence #{idx} | Domain: {super_cat} | Related Conditions: {covered[:75]}...]\n"
                f"{doc.page_content.strip()}"
            )
            
        return "\n\n".join(evidence_blocks)