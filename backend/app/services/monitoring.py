from prometheus_client import Counter, Histogram, Gauge
import time

# Metrics
request_counter = Counter(
    'dormmate_requests_total',
    'Total number of requests',
    ['endpoint', 'status']
)

request_latency = Histogram(
    'dormmate_request_latency_seconds',
    'Request latency in seconds',
    ['endpoint'],
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 1.0, 2.0, 5.0]
)

gpu_memory_usage = Gauge(
    'dormmate_gpu_memory_bytes',
    'GPU memory usage in bytes',
    ['device_id']
)

gpu_utilization = Gauge(
    'dormmate_gpu_utilization_percent',
    'GPU utilization percentage',
    ['device_id']
)

model_inference_time = Histogram(
    'dormmate_model_inference_seconds',
    'Model inference time in seconds',
    ['model_name'],
    buckets=[0.01, 0.05, 0.1, 0.2, 0.5, 1.0]
)

batch_size_gauge = Gauge(
    'dormmate_batch_size',
    'Current batch size being processed'
)

def setup_metrics():
    """Setup Prometheus metrics"""
    pass

def record_request(endpoint: str, status: str, latency: float):
    """Record request metrics"""
    request_counter.labels(endpoint=endpoint, status=status).inc()
    request_latency.labels(endpoint=endpoint).observe(latency)

def record_model_inference(model_name: str, inference_time: float):
    """Record model inference time"""
    model_inference_time.labels(model_name=model_name).observe(inference_time)

def update_gpu_metrics():
    """Update GPU metrics"""
    try:
        import torch
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                memory_allocated = torch.cuda.memory_allocated(i)
                memory_reserved = torch.cuda.memory_reserved(i)
                gpu_memory_usage.labels(device_id=str(i)).set(memory_allocated)
    except Exception:
        pass

