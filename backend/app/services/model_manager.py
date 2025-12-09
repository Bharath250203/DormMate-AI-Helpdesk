import torch
import asyncio
import time
from typing import Optional, List, Dict, Any
import numpy as np
from app.models.intent_classifier import IntentClassifier
from app.models.entity_extractor import EntityExtractor
from app.services.retrieval_service import RetrievalService
from app.services.cuda_ops import CudaOperations
import logging

logger = logging.getLogger(__name__)

class ModelManager:
    """Manages GPU-accelerated AI models with optimized batching and memory management"""
    
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.intent_model: Optional[IntentClassifier] = None
        self.entity_model: Optional[EntityExtractor] = None
        self.retrieval_service: Optional[RetrievalService] = None
        self.cuda_ops: Optional[CudaOperations] = None
        self.batch_size = 32
        self.request_queue: asyncio.Queue = asyncio.Queue()
        self.processing = False
        
    async def initialize(self):
        """Initialize all models and services"""
        logger.info(f"Initializing models on device: {self.device}")
        
        # Initialize models
        self.intent_model = IntentClassifier(device=self.device)
        await self.intent_model.load()
        
        self.entity_model = EntityExtractor(device=self.device)
        await self.entity_model.load()
        
        # Initialize retrieval service with FAISS-GPU
        self.retrieval_service = RetrievalService(device=self.device)
        await self.retrieval_service.initialize()
        
        # Initialize CUDA operations
        self.cuda_ops = CudaOperations(device=self.device)
        await self.cuda_ops.initialize()
        
        logger.info("All models initialized successfully")
    
    def is_gpu_available(self) -> bool:
        """Check if GPU is available"""
        return torch.cuda.is_available()
    
    async def process_batch(self, requests: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process a batch of requests with optimized GPU operations"""
        if not requests:
            return []
        
        start_time = time.time()
        
        # Extract texts
        texts = [req["text"] for req in requests]
        
        # Parallel model inference
        intent_task = self.intent_model.predict_batch(texts)
        entity_task = self.entity_model.extract_batch(texts)
        retrieval_task = self.retrieval_service.search_batch(texts)
        
        # Wait for all models
        intents, entities, retrieval_results = await asyncio.gather(
            intent_task, entity_task, retrieval_task
        )
        
        # Use CUDA operations for reranking
        if self.cuda_ops and len(retrieval_results) > 0:
            reranked_results = await self.cuda_ops.rerank_batch(
                texts, retrieval_results
            )
        else:
            reranked_results = retrieval_results
        
        # Combine results
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000
        
        results = []
        for i, req in enumerate(requests):
            results.append({
                "id": req.get("id"),
                "text": req.get("text"),  # Include original text
                "intent": intents[i] if i < len(intents) else {},
                "entities": entities[i] if i < len(entities) else [],
                "retrieval": reranked_results[i] if i < len(reranked_results) else [],
                "latency_ms": latency_ms
            })
        
        return results
    
    async def process_request(self, text: str, request_id: Optional[str] = None) -> Dict[str, Any]:
        """Process a single request (batched internally for efficiency)"""
        request = {"id": request_id, "text": text}
        results = await self.process_batch([request])
        return results[0] if results else {}
    
    async def cleanup(self):
        """Cleanup resources"""
        logger.info("Cleaning up models...")
        if self.intent_model:
            await self.intent_model.cleanup()
        if self.entity_model:
            await self.entity_model.cleanup()
        if self.retrieval_service:
            await self.retrieval_service.cleanup()
        if self.cuda_ops:
            await self.cuda_ops.cleanup()
        
        # Clear CUDA cache
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

