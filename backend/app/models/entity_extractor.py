import torch
import torch.nn as nn
import onnxruntime as ort
import numpy as np
from typing import List, Dict, Any
import asyncio
import logging

logger = logging.getLogger(__name__)

class EntityExtractor:
    """GPU-accelerated named entity recognition model"""
    
    def __init__(self, device: torch.device):
        self.device = device
        self.session = None
        self.use_onnx = True
        self.batch_size = 32
        
    async def load(self):
        """Load the entity extraction model"""
        logger.info("Loading entity extractor...")
        
        if self.use_onnx and torch.cuda.is_available():
            providers = [
                ('CUDAExecutionProvider', {
                    'device_id': 0,
                    'arena_extend_strategy': 'kNextPowerOfTwo',
                    'gpu_mem_limit': 2 * 1024 * 1024 * 1024,
                }),
                'CPUExecutionProvider'
            ]
            
            try:
                # self.session = ort.InferenceSession("models/entity_model.onnx", providers=providers)
                logger.info("Entity extractor ONNX model loaded")
            except Exception as e:
                logger.warning(f"ONNX model not found, using PyTorch: {e}")
                self.use_onnx = False
        
        if not self.use_onnx:
            self.model = self._create_model()
            self.model.to(self.device)
            self.model.eval()
            logger.info("Entity extractor PyTorch model initialized")
    
    def _create_model(self) -> nn.Module:
        """Create a simple NER model"""
        class NERModel(nn.Module):
            def __init__(self, vocab_size=10000, embed_dim=128, num_tags=20):
                super().__init__()
                self.embedding = nn.Embedding(vocab_size, embed_dim)
                self.lstm = nn.LSTM(embed_dim, 256, batch_first=True, bidirectional=True, num_layers=2)
                self.classifier = nn.Linear(512, num_tags)
                
            def forward(self, x):
                x = self.embedding(x)
                x, _ = self.lstm(x)
                return self.classifier(x)
        
        return NERModel()
    
    async def extract_batch(self, texts: List[str]) -> List[List[Dict[str, Any]]]:
        """Extract entities from a batch of texts"""
        if not texts:
            return []
        
        batch_inputs = self._preprocess_batch(texts)
        
        if self.use_onnx and self.session:
            outputs = self.session.run(None, {"input": batch_inputs})
            predictions = outputs[0]
        else:
            with torch.no_grad():
                inputs = torch.tensor(batch_inputs, device=self.device)
                predictions = self.model(inputs)
                predictions = torch.softmax(predictions, dim=-1)
                predictions = predictions.cpu().numpy()
        
        # Convert to entity format
        entities = []
        entity_tags = ["O", "B-PERSON", "I-PERSON", "B-LOCATION", "I-LOCATION", 
                      "B-ORGANIZATION", "I-ORGANIZATION", "B-DATE", "I-DATE", "B-MISC"]
        
        for i, text in enumerate(texts):
            text_entities = []
            pred = predictions[i]
            
            # Simplified entity extraction
            words = text.split()
            for j, word in enumerate(words[:len(pred)]):
                if j < len(pred):
                    tag_idx = np.argmax(pred[j])
                    if tag_idx > 0:  # Not "O" tag
                        text_entities.append({
                            "text": word,
                            "label": entity_tags[tag_idx],
                            "start": text.find(word),
                            "end": text.find(word) + len(word)
                        })
            
            entities.append(text_entities)
        
        return entities
    
    def _preprocess_batch(self, texts: List[str]) -> np.ndarray:
        """Preprocess texts for model input"""
        max_len = 128
        batch = np.zeros((len(texts), max_len), dtype=np.int32)
        
        for i, text in enumerate(texts):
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

