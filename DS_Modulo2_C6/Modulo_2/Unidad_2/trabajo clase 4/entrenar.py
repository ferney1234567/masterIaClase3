import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

df = pd.read_csv("estudiantes.csv")
X = df.drop(columns=["pasa"])
y = df["pasa"]

numericas = ["horas_estudio", "asistencia", "notas_previas"]
categoricas = ["jornada"]

preprocesador = ColumnTransformer([
    ("num", StandardScaler(), numericas),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categoricas),
])

pipeline = Pipeline([
    ("preprocesador", preprocesador),
    ("modelo", LogisticRegression(max_iter=1000)),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
pipeline.fit(X_train, y_train)

print("Exactitud:", round(pipeline.score(X_test, y_test), 4))
joblib.dump(pipeline, "modelo_estudiantes.joblib")
