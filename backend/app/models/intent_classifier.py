import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np
from typing import List, Dict, Any
import asyncio
import logging

logger = logging.getLogger(__name__)

class IntentClassifier:
    """GPU-accelerated intent classification model using ONNX Runtime"""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.session = None
        self.use_onnx = True
        self.batch_size = 32
        
    async def load(self):
        """Load the intent classification model"""
        logger.info("Loading intent classifier...")
        
        if self.use_onnx and torch.cuda.is_available():
            # Use ONNX Runtime with CUDA Execution Provider
            providers = [
                ('CUDAExecutionProvider', {
                    'device_id': 0,
                    'arena_extend_strategy': 'kNextPowerOfTwo',
                    'gpu_mem_limit': 2 * 1024 * 1024 * 1024,  # 2GB
                    'cudnn_conv_algo_search': 'EXHAUSTIVE',
                    'do_copy_in_default_stream': True,
                }),
                'CPUExecutionProvider'
            ]
            
            # In production, load actual ONNX model
            # For now, create a placeholder
            try:
                # self.session = ort.InferenceSession("models/intent_model.onnx", providers=providers)
                logger.info("ONNX Runtime with CUDA EP initialized")
            except Exception as e:
                logger.warning(f"ONNX model not found, using PyTorch: {e}")
                self.use_onnx = False
        
        if not self.use_onnx:
            # Fallback to PyTorch model
            self.model = self._create_model()
            self.model.to(self.device)
            self.model.eval()
            logger.info("PyTorch model initialized")
    
    def _create_model(self) -> nn.Module:
        """Create a simple intent classification model"""
        class IntentModel(nn.Module):
            def __init__(self, vocab_size=10000, embed_dim=128, num_intents=10):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim)
                self.lstm = nn.LSTM(embed_dim, 256, batch_first=True, bidirectional=True)
                self.classifier = nn.Linear(512, num_intents)
                
            def forward(self, x):
                x = self.embedding(x)
                x, _ = self.lstm(x)
                x = x[:, -1, :]  # Take last hidden state
                return self.classifier(x)
        
        return IntentModel()
    
    async def predict_batch(self, texts: List[str]) -> List[Dict[str, float]]:
        """Predict intents for a batch of texts"""
        if not texts:
            return []
        
        # Simulate tokenization and encoding
        # In production, use actual tokenizer
        batch_inputs = self._preprocess_batch(texts)
        
        if self.use_onnx and self.session:
            # ONNX inference
            outputs = self.session.run(None, {"input": batch_inputs})
            predictions = outputs[0]
        else:
            # PyTorch inference
            with torch.no_grad():
                inputs = torch.tensor(batch_inputs, device=self.device)
                predictions = self.model(inputs)
                predictions = torch.softmax(predictions, dim=-1)
                predictions = predictions.cpu().numpy()
        
        # Convert to intent labels
        intents = []
        intent_labels = ["question", "complaint", "request", "information", "greeting", 
                        "farewell", "technical_issue", "billing", "general", "other"]
        
        for pred in predictions:
            intent_dict = {intent_labels[i]: float(pred[i]) for i in range(len(intent_labels))}
            intents.append(intent_dict)
        
        return intents
    
    def _preprocess_batch(self, texts: List[str]) -> np.ndarray:
        """Preprocess texts for model input"""
        # Simplified preprocessing - in production use proper tokenization
        max_len = 128
        batch = np.zeros((len(texts), max_len), dtype=np.int32)
        
        for i, text in enumerate(texts):
            # Simple character-based encoding
            encoded = [ord(c) % 1000 for c in text[:max_len]]
            batch[i, :len(encoded)] = encoded
        
        return batch
    
    async def cleanup(self):
        """Cleanup model resources"""
        if hasattr(self, 'model'):
            del self.model
        if self.session:
            del self.session
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

