import numpy as np
import pandas as pd

np.random.seed(42)
N = 500

horas_estudio = np.random.randint(1, 40, N)
asistencia = np.random.randint(0, 100, N)
notas_previas = np.random.randint(0, 100, N)
jornada = np.random.choice(["Diurno", "Nocturno", "Fin de Semana"], N)

# Calcular probabilidad de aprobación basada en factores
base_prob = (horas_estudio / 40) * 0.4 + (asistencia / 100) * 0.3 + (notas_previas / 100) * 0.3
ajuste_jornada = np.where(jornada == "Diurno", 0.1, np.where(jornada == "Nocturno", -0.05, 0))
prob_aprobacion = base_prob + ajuste_jornada + np.random.normal(0, 0.1, N)
pasa = (prob_aprobacion > 0.5).astype(int)

df = pd.DataFrame({
    "horas_estudio": horas_estudio,
    "asistencia": asistencia,
    "notas_previas": notas_previas,
    "jornada": jornada,
    "pasa": pasa,
})
df.to_csv("estudiantes.csv", index=False)
print("Filas:", len(df), "| Aprobados:", int(df.pasa.sum()))
