from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import make_asgi_app
import asyncio
import time
from contextlib import asynccontextmanager

from app.api.routes import router, set_model_manager
from app.services.monitoring import setup_metrics
from app.services.model_manager import ModelManager

# Global model manager
model_manager = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global model_manager
    model_manager = ModelManager()
    await model_manager.initialize()
    set_model_manager(model_manager)
    yield
    # Shutdown
    if model_manager:
        await model_manager.cleanup()

app = FastAPI(
    title="DormMate AI Helpdesk Assistant",
    description="GPU-accelerated AI helpdesk assistant with sub-500ms latency",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api")

# Prometheus metrics
metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)

# Setup custom metrics
setup_metrics()

@app.get("/")
async def root():
    return {
        "message": "DormMate AI Helpdesk Assistant",
        "status": "running",
        "gpu_available": model_manager.is_gpu_available() if model_manager else False
    }

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "gpu_available": model_manager.is_gpu_available() if model_manager else False
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

