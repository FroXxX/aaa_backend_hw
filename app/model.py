import time
import logging

import torch
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

MODEL_NAME = "sergeyzh/rubert-mini-frida"


class EmbeddingModel:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model: SentenceTransformer | None = None

    def load(self) -> None:
        logger.info("Loading model %s on %s ...", self.model_name, self.device)
        start = time.perf_counter()
        self._model = SentenceTransformer(self.model_name, device=self.device)
        elapsed = time.perf_counter() - start
        logger.info("Model loaded in %.2f s on %s", elapsed, self.device)

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    def encode(self, text: str) -> tuple[list[float], float]:
        if self._model is None:
            raise RuntimeError("Model is not loaded. Call load() first.")
        start = time.perf_counter()
        embedding = self._model.encode(text, normalize_embeddings=True)
        inference_ms = (time.perf_counter() - start) * 1000
        return embedding.tolist(), inference_ms
