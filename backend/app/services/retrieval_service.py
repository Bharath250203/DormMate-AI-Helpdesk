import faiss
import numpy as np
import torch
from typing import List, Dict, Any
import asyncio
import logging
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

class RetrievalService:
    """FAISS-GPU based retrieval service for semantic search"""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.index = None
        self.encoder = None
        self.dimension = 384
        self.use_gpu = torch.cuda.is_available()
        self.knowledge_base = []
        
    async def initialize(self):
        """Initialize FAISS index and encoder"""
        logger.info("Initializing retrieval service...")
        
        # Initialize sentence transformer encoder
        self.encoder = SentenceTransformer('all-MiniLM-L6-v2')
        if self.use_gpu:
            self.encoder = self.encoder.to(self.device)
        
        # Create FAISS index
        if self.use_gpu:
            # Use GPU resources
            res = faiss.StandardGpuResources()
            self.index = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.index_cpu_to_gpu(res, 0, self.index)
            logger.info("FAISS-GPU index created")
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
            logger.info("FAISS CPU index created")
        
        # Initialize with sample knowledge base
        await self._initialize_knowledge_base()
    
    async def _initialize_knowledge_base(self):
        """Initialize knowledge base with sample documents"""
        sample_docs = [
            "How do I reset my password?",
            "Where is the dining hall located?",
            "What are the dormitory rules?",
            "How can I report a maintenance issue?",
            "What are the quiet hours?",
            "How do I access the laundry room?",
            "Where can I find study spaces?",
            "How do I connect to WiFi?",
            "What are the meal plan options?",
            "How do I submit a work order?"
        ]
        
        self.knowledge_base = sample_docs
        
        # Encode and add to index
        embeddings = self.encoder.encode(sample_docs, convert_to_numpy=True, show_progress_bar=False)
        embeddings = embeddings.astype('float32')
        
        # Normalize for cosine similarity
        faiss.normalize_L2(embeddings)
        
        self.index.add(embeddings)
        logger.info(f"Added {len(sample_docs)} documents to knowledge base")
    
    async def search_batch(self, queries: List[str], k: int = 5) -> List[List[Dict[str, Any]]]:
        """Search knowledge base for a batch of queries"""
        if not queries or self.index is None:
            return [[] for _ in queries]
        
        # Encode queries
        query_embeddings = self.encoder.encode(
            queries, 
            convert_to_numpy=True, 
            show_progress_bar=False,
            batch_size=32
        )
        query_embeddings = query_embeddings.astype('float32')
        
        # Normalize
        faiss.normalize_L2(query_embeddings)
        
        # Search
        distances, indices = self.index.search(query_embeddings, k)
        
        # Format results
        results = []
        for i, query in enumerate(queries):
            query_results = []
            for j, idx in enumerate(indices[i]):
                if idx < len(self.knowledge_base):
                    query_results.append({
                        "text": self.knowledge_base[idx],
                        "score": float(1.0 - distances[i][j]),  # Convert distance to similarity
                        "index": int(idx)
                    })
            results.append(query_results)
        
        return results
    
    async def add_documents(self, documents: List[str]):
        """Add new documents to the knowledge base"""
        if not documents:
            return
        
        embeddings = self.encoder.encode(
            documents, 
            convert_to_numpy=True, 
            show_progress_bar=False
        )
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        self.index.add(embeddings)
        self.knowledge_base.extend(documents)
        logger.info(f"Added {len(documents)} new documents")
    
    async def cleanup(self):
        """Cleanup resources"""
        if self.index:
            del self.index
        if self.encoder:
            del self.encoder
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

