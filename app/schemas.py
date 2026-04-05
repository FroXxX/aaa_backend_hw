from pydantic import BaseModel


class EmbedRequest(BaseModel):
    text: str


class EmbedResponse(BaseModel):
    embedding: list[float]
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_name: str
