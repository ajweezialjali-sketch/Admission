from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn import metrics

app = FastAPI(title="Graduate Admission Prediction API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DATA_PATH = "graduate_admission.csv"

# ======================
# Train on startup
# ======================
data = pd.read_csv(DATA_PATH)

# ✅ تنظيف أسماء الأعمدة من المسافات
data.columns = data.columns.str.strip()

TARGET_COL = "Chance of Admit"

FEATURE_COLUMNS = [
    "GRE Score",
    "TOEFL Score",
    "University Rating",
    "SOP",
    "LOR",
    "GPA",
    "Research",
]

missing_cols = [c for c in FEATURE_COLUMNS + [TARGET_COL] if c not in data.columns]
if missing_cols:
    raise ValueError(f"Missing columns in CSV: {missing_cols}")

X = data[FEATURE_COLUMNS]
y = data[TARGET_COL]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train_s, y_train)

y_pred = model.predict(X_test_s)
MAE = float(metrics.mean_absolute_error(y_test, y_pred))
MSE = float(metrics.mean_squared_error(y_test, y_pred))
RMSE = float(np.sqrt(MSE))
R2 = float(metrics.r2_score(y_test, y_pred))


# ======================
# Input schema (بالحدود الصحيحة)
# ======================
class AdmissionInput(BaseModel):
    gre_score: float = Field(..., ge=0, le=340, description="GRE Score (0-340)")
    toefl_score: float = Field(..., ge=0, le=120, description="TOEFL Score (0-120)")
    university_rating: int = Field(..., ge=1, le=5, description="University Rating (1-5)")
    sop: float = Field(..., ge=0, le=5, description="SOP (0-5)")
    lor: float = Field(..., ge=0, le=5, description="LOR (0-5)")
    gpa: float = Field(..., ge=0, le=10, description="GPA (0-10)")
    research: int = Field(..., ge=0, le=1, description="Research (0 or 1)")


@app.get("/")
def home():
    return {
        "message": "API is running",
        "feature_columns": FEATURE_COLUMNS,
        "endpoints": ["/metrics", "/predict"],
    }


@app.get("/metrics")
def get_metrics():
    return {"MAE": MAE, "MSE": MSE, "RMSE": RMSE, "R2": R2}


THRESHOLD = 70.0  # العتبة (70%)

@app.post("/predict")
def predict(inp: AdmissionInput):
    x = np.array([[
        inp.gre_score,
        inp.toefl_score,
        inp.university_rating,
        inp.sop,
        inp.lor,
        inp.gpa,
        inp.research
    ]], dtype=float)

    x_s = scaler.transform(x)
    pred = float(model.predict(x_s)[0])

    # قصّ بين 0 و 1
    pred_clipped = float(np.clip(pred, 0.0, 1.0))

    pct = pred_clipped * 100.0
    decision = "مقبول" if pct >= THRESHOLD else "مرفوض"

    return {
        "نسبة_القبول": pred_clipped,
        "نسبة_القبول_في_مئة": pct,
        "القرار": decision,
        "العتبة": THRESHOLD
    }

