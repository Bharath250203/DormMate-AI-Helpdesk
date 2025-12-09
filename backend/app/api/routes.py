from fastapi import APIRouter, HTTPException, Depends
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import time
import logging

from app.services.model_manager import ModelManager
from app.services.monitoring import (
    record_request, 
    record_model_inference,
    update_gpu_metrics,
    batch_size_gauge
)

logger = logging.getLogger(__name__)
router = APIRouter()

# Global model manager (injected via dependency)
_model_manager: Optional[ModelManager] = None

def set_model_manager(manager: ModelManager):
    """Set the global model manager"""
    global _model_manager
    _model_manager = manager

def get_model_manager() -> ModelManager:
    """Dependency to get model manager"""
    global _model_manager
    if _model_manager is None:
        raise HTTPException(status_code=503, detail="Model manager not initialized")
    return _model_manager

class ChatRequest(BaseModel):
    message: str
    request_id: Optional[str] = None

class ChatResponse(BaseModel):
    response: str
    intent: Dict[str, float]
    entities: List[Dict[str, Any]]
    relevant_docs: List[Dict[str, Any]]
    latency_ms: float
    request_id: Optional[str] = None

class BatchChatRequest(BaseModel):
    messages: List[str]
    request_ids: Optional[List[str]] = None

class BatchChatResponse(BaseModel):
    results: List[ChatResponse]

@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    model_manager: ModelManager = Depends(get_model_manager)
):
    """Process a single chat message"""
    start_time = time.time()
    
    try:
        # Process request
        result = await model_manager.process_request(
            request.message, 
            request.request_id
        )
        
        # Generate response (simplified)
        response_text = f"Based on your query about '{request.message}', I found relevant information."
        if result.get("retrieval"):
            top_doc = result["retrieval"][0] if result["retrieval"] else None
            if top_doc:
                response_text = f"I found this information: {top_doc.get('text', '')}"
        
        latency = (time.time() - start_time) * 1000
        
        # Record metrics
        record_request("chat", "success", latency / 1000)
        update_gpu_metrics()
        
        return ChatResponse(
            response=response_text,
            intent=result.get("intent", {}),
            entities=result.get("entities", []),
            relevant_docs=result.get("retrieval", [])[:5],
            latency_ms=latency,
            request_id=result.get("id")
        )
    
    except Exception as e:
        logger.error(f"Error processing chat request: {e}")
        record_request("chat", "error", (time.time() - start_time))
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/chat/batch", response_model=BatchChatResponse)
async def chat_batch(
    request: BatchChatRequest,
    model_manager: ModelManager = Depends(get_model_manager)
):
    """Process a batch of chat messages (optimized for throughput)"""
    start_time = time.time()
    
    try:
        # Prepare batch requests
        batch_requests = []
        for i, message in enumerate(request.messages):
            req_id = None
            if request.request_ids and i < len(request.request_ids):
                req_id = request.request_ids[i]
            batch_requests.append({"id": req_id, "text": message})
        
        # Update batch size metric
        batch_size_gauge.set(len(batch_requests))
        
        # Process batch
        results = await model_manager.process_batch(batch_requests)
        
        # Format responses
        chat_responses = []
        for result in results:
            response_text = f"Processed: {result.get('text', '')}"
            if result.get("retrieval"):
                top_doc = result["retrieval"][0] if result["retrieval"] else None
                if top_doc:
                    response_text = f"Found: {top_doc.get('text', '')}"
            
            chat_responses.append(ChatResponse(
                response=response_text,
                intent=result.get("intent", {}),
                entities=result.get("entities", []),
                relevant_docs=result.get("retrieval", [])[:5],
                latency_ms=result.get("latency_ms", 0),
                request_id=result.get("id")
            ))
        
        latency = (time.time() - start_time) * 1000
        
        # Record metrics
        record_request("chat_batch", "success", latency / 1000)
        update_gpu_metrics()
        
        return BatchChatResponse(results=chat_responses)
    
    except Exception as e:
        logger.error(f"Error processing batch request: {e}")
        record_request("chat_batch", "error", (time.time() - start_time))
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/health")
async def health():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": time.time()
    }

@router.get("/metrics/info")
async def metrics_info():
    """Get metrics information"""
    update_gpu_metrics()
    return {
        "message": "Metrics available at /metrics endpoint"
    }

