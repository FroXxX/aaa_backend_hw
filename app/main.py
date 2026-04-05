import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from app.model import EmbeddingModel
from app.schemas import EmbedRequest, EmbedResponse, HealthResponse

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


def get_model(request: Request) -> EmbeddingModel:
    return request.app.state.model


@asynccontextmanager
async def lifespan(app: FastAPI):
    model = EmbeddingModel()
    model.load()
    app.state.model = model
    yield


app = FastAPI(
    title="Inference Service",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health(request: Request):
    model = get_model(request)
    return HealthResponse(status="ok", model_name=model.model_name)


@app.post("/embed", response_model=EmbedResponse)
async def embed(body: EmbedRequest, request: Request):
    model = get_model(request)
    embedding, inference_ms = model.encode(body.text)
    return EmbedResponse(embedding=embedding, inference_time_ms=round(inference_ms, 2))
