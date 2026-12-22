"""
API REST du prototype : expose la classe Predictor (détecteur + type d'attaque).

Lancement, depuis la racine du dépôt :

    uvicorn nids.api:app --host 0.0.0.0 --port 8000

Routes :
    GET  /health     état du service et modèles chargés
    GET  /features   les 77 features attendues, dans l'ordre
    POST /predict    prédiction pour un ou plusieurs flux
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .predict import Predictor

MAX_FLOWS = 1000


class PredictRequest(BaseModel):
    flows: list[dict[str, float]] = Field(
        min_length=1,
        max_length=MAX_FLOWS,
        description="Flux réseau, chacun décrit par ses 77 features {nom: valeur}",
    )


class Prediction(BaseModel):
    label: Literal["BENIGN", "ATTACK"]
    attack_score: float
    threshold: float
    attack_type: str | None = None


class PredictResponse(BaseModel):
    predictions: list[Prediction]


predictor: Predictor | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global predictor
    predictor = Predictor()
    yield


app = FastAPI(
    title="Network Intrusion Detection",
    description="Détection d'intrusion réseau en deux étapes : BENIGN ou ATTACK, puis le type d'attaque.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "detector": predictor.meta["modele"],
        "threshold": predictor.threshold,
        "n_features": len(predictor.features),
        "attack_types": predictor.stage2 is not None,
    }


@app.get("/features")
def features() -> list[str]:
    return predictor.features


@app.post("/predict")
def predict(request: PredictRequest) -> PredictResponse:
    try:
        results = predictor.predict(request.flows)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    return PredictResponse(predictions=[Prediction(**r) for r in results])
