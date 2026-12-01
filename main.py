from contextlib import asynccontextmanager
import os
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

MODEL_PATH = Path(__file__).resolve().parent / "models/cloro_residual.joblib"
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173"


class DatosPrediccion(BaseModel):
    provincia: str = Field(min_length=1, max_length=80)
    distrito: str = Field(min_length=1, max_length=100)
    prestador: str = Field(min_length=1, max_length=120)
    periodo: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")

    @field_validator("provincia", "distrito", "prestador")
    @classmethod
    def normalizar_texto(cls, valor: str) -> str:
        valor = valor.strip().upper()
        if not valor:
            raise ValueError("El campo no puede estar vacio.")
        return valor


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.paquete = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    yield


app = FastAPI(title="Residual API", lifespan=lifespan)
origins = os.getenv("RESIDUAL_CORS_ORIGINS", DEFAULT_ORIGINS).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins if origin.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": app.state.paquete is not None}


def obtener_paquete():
    paquete = app.state.paquete
    if paquete is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo no disponible. Ejecuta train_model.py con --save-model.",
        )
    return paquete


@app.get("/api/catalogos")
def catalogos():
    return obtener_paquete()["catalogos"]


@app.post("/api/prediccion")
def predecir(datos: DatosPrediccion):
    paquete = obtener_paquete()
    opciones = paquete["catalogos"]
    if datos.provincia not in opciones["provincias"]:
        raise HTTPException(
            status_code=422, detail="Provincia no disponible en el dataset."
        )
    distritos = opciones["distritos_por_provincia"].get(datos.provincia, [])
    if datos.distrito not in distritos:
        raise HTTPException(
            status_code=422,
            detail="Distrito no corresponde a la provincia seleccionada.",
        )
    if datos.prestador not in opciones["prestadores"]:
        raise HTTPException(
            status_code=422, detail="Prestador no disponible en el dataset."
        )

    anio, mes = (int(parte) for parte in datos.periodo.split("-"))
    features = pd.DataFrame(
        [
            {
                "nom_prov": datos.provincia,
                "nom_dist": datos.distrito,
                "prestador": datos.prestador,
                "mes": str(mes),
                "anio": anio,
            }
        ]
    )
    prediccion = float(paquete["model"].predict(features)[0])
    return {
        "prediccion_clo_resid": round(prediccion, 3),
        "unidad": "mg/L",
        "nota": "Estimacion academica; no reemplaza una medicion de campo.",
    }
