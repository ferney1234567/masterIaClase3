import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

pipeline = joblib.load("modelo_estudiantes.joblib")
app = FastAPI(title="API Prediccion Aprobacion Estudiantes")

class Estudiante(BaseModel):
    horas_estudio: int = Field(ge=0, le=100)
    asistencia: int = Field(ge=0, le=100)
    notas_previas: int = Field(ge=0, le=100)
    jornada: str

class Prediccion(BaseModel):
    aprobado: bool
    probabilidad: float

@app.post("/predecir", response_model=Prediccion)
def predecir(est: Estudiante):
    datos = pd.DataFrame([est.model_dump()])
    pred = pipeline.predict(datos)[0]
    proba = pipeline.predict_proba(datos)[0][1]
    return Prediccion(
        aprobado=bool(pred),
        probabilidad=round(float(proba), 4),
    )
