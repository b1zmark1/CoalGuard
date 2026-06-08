"""Lightweight FastAPI backend for CoalGuard demo (SQLite storage).

Endpoints (JSON):
- GET /health                -> {"status": "ok"}
- GET /stacks               -> stacks with 3-day risk flag/probability
- GET /forecast             -> aggregated per-day risk calendar
- GET /climate?stack_id=ID  -> climate timeseries for a stack
- GET /metrics              -> recall/precision/F1 per stack
- GET /users                -> list users
- POST /users               -> create user
- POST /upload              -> accept CSV upload, log history
- GET /upload/history       -> upload history records
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
import os
from typing import Dict, List, Optional, Tuple

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from secrets import compare_digest
from sqlalchemy import Boolean, Column, Date, DateTime as SATime, Float, ForeignKey, Integer, String, create_engine, func
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_fscore_support
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None  # type: ignore
try:
    import mlflow
    import mlflow.catboost
except ImportError:
    mlflow = None  # type: ignore
import DataFeaturing as df_utils

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "db.sqlite3"
DATA_PATH = BASE_DIR.parent / "Data"
DATABASE_URL = f"sqlite:///{DB_PATH}"
CAT_MODEL_RUN_ID = os.getenv("MLFLOW_RUN_ID", "34214489d900447da36aee79bfa0880f")
CAT_MODEL_ARTIFACT = os.getenv("MLFLOW_ARTIFACT_PATH", "cat_model")
MODEL_THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.5"))
AIR_TEMP_THRESHOLD = float(os.getenv("AIR_TEMP_THRESHOLD", "50.0"))

df_utils.DATA_DIR = DATA_PATH  # ensure pipeline reads project-level Data folder

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
Base = declarative_base()


# ---------------------- Models ---------------------- #
class Stack(Base):
    __tablename__ = "stacks"
    id = Column(String, primary_key=True, index=True)
    location = Column(String, nullable=False)
    temp = Column(Float, nullable=False)
    risk3d = Column(Boolean, default=False)
    probability = Column(Float, default=0.0)
    grade = Column(String, default="UNK")

    forecasts = relationship("Forecast", back_populates="stack")
    climate_points = relationship("ClimatePoint", back_populates="stack")
    metrics = relationship("Metric", back_populates="stack", uselist=False)


class Forecast(Base):
    __tablename__ = "forecasts"
    id = Column(Integer, primary_key=True)
    stack_id = Column(String, ForeignKey("stacks.id"), nullable=False, index=True)
    fire_date = Column(Date, nullable=False)
    risk = Column(Float, default=0.0)
    note = Column(String, default="")

    stack = relationship("Stack", back_populates="forecasts")


class ClimatePoint(Base):
    __tablename__ = "climate"
    id = Column(Integer, primary_key=True)
    stack_id = Column(String, ForeignKey("stacks.id"), nullable=False, index=True)
    point_date = Column(Date, nullable=False)
    temp = Column(Float, nullable=False)
    humidity = Column(Float, nullable=False)
    wind = Column(Float, nullable=False)

    stack = relationship("Stack", back_populates="climate_points")


class Metric(Base):
    __tablename__ = "metrics"
    id = Column(Integer, primary_key=True)
    stack_id = Column(String, ForeignKey("stacks.id"), nullable=False, unique=True)
    recall = Column(Float, default=0.0)
    precision = Column(Float, default=0.0)
    f1 = Column(Float, default=0.0)
    status = Column(String, default="ok")

    stack = relationship("Stack", back_populates="metrics")


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    name = Column(String, nullable=False)
    email = Column(String, nullable=False, unique=True)
    role = Column(String, default="operator")
    status = Column(String, default="active")


class UploadHistory(Base):
    __tablename__ = "uploads"
    id = Column(Integer, primary_key=True)
    created_at = Column(SATime, default=dt.datetime.utcnow)
    filename = Column(String, nullable=False)
    status = Column(String, default="uploaded")
    rows = Column(Integer, default=0)
    message = Column(String, default="")


class Fire(Base):
    __tablename__ = "fires"
    id = Column(Integer, primary_key=True)
    stack_id = Column(String, ForeignKey("stacks.id"), nullable=False, index=True)
    start_date = Column(Date, nullable=False)
    end_date = Column(Date, nullable=True)
    report_date = Column(Date, nullable=False)
    weight_t = Column(Float, nullable=True)
    grade = Column(String, nullable=True)
    storage_id = Column(String, nullable=True)
    
    stack = relationship("Stack")


# ---------------------- Schemas ---------------------- #
class StackOut(BaseModel):
    id: str
    location: str
    temp: float
    risk3d: bool
    probability: float
    grade: str

    class Config:
        from_attributes = True


class ForecastOut(BaseModel):
    date: dt.date
    risk: float
    stacks: List[str]
    note: str


class ClimatePointOut(BaseModel):
    date: dt.date = Field(alias="point_date")
    temp: float
    humidity: float
    wind: float

    class Config:
        from_attributes = True
        populate_by_name = True


class MetricOut(BaseModel):
    stack_id: str
    forecast: str
    actual: str
    recall: float
    precision: float
    f1: float
    status: str


class UserIn(BaseModel):
    name: str
    email: str
    role: str = "operator"
    status: str = "active"


class UserOut(UserIn):
    id: int

    class Config:
        from_attributes = True


class UploadOut(BaseModel):
    id: int
    created_at: dt.datetime
    filename: str
    status: str
    rows: int
    message: str

    class Config:
        from_attributes = True


class FireOut(BaseModel):
    id: int
    stack_id: str
    start_date: dt.date
    end_date: Optional[dt.date]
    report_date: dt.date
    weight_t: Optional[float]
    grade: Optional[str]
    storage_id: Optional[str]

    class Config:
        from_attributes = True


class PredictRequest(BaseModel):
    features: dict
    stack_id: Optional[str] = None


class PredictResponse(BaseModel):
    run_id: str
    threshold: float
    risk: float
    risk_flag: bool
    stack_id: Optional[str] = None


# ---------------------- App and dependencies ---------------------- #
app = FastAPI(title="CoalGuard API", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security = HTTPBasic()

cat_model: Optional[CatBoostClassifier] = None  # type: ignore
cat_model_run_id: Optional[str] = CAT_MODEL_RUN_ID


def get_session():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def verify_credentials(credentials: HTTPBasicCredentials = Depends(security)):
    correct_username = "admin"
    correct_password = "1234"
    if not (compare_digest(credentials.username, correct_username) and 
            compare_digest(credentials.password, correct_password)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Basic"},
    )
    return credentials.username


# ---------------------- Data pipeline helpers ---------------------- #
def _mode_value(series: pd.Series) -> Optional[str]:
    series = series.dropna()
    if series.empty:
        return None
    return str(series.mode().iloc[0])


def _sigmoid(arr: np.ndarray) -> np.ndarray:
    arr = np.clip(arr, -15, 15)
    return 1 / (1 + np.exp(-arr))


def build_storage_map(temperature: pd.DataFrame, supplies: pd.DataFrame) -> Dict[str, str]:
    frames = []
    if "storage_id" in temperature.columns:
        frames.append(temperature[["stack_id", "storage_id"]])
    if "storage_id" in supplies.columns:
        frames.append(supplies[["stack_id", "storage_id"]])
    if not frames:
        return {}
    mapping: Dict[str, str] = {}
    merged = pd.concat(frames, ignore_index=True)
    for stack_id, group in merged.groupby("stack_id"):
        val = _mode_value(group["storage_id"])
        if val:
            mapping[str(stack_id)] = str(val)
    return mapping


def compute_proba(calendar: pd.DataFrame, X: pd.DataFrame) -> np.ndarray:
    if cat_model is not None:
        feature_names = list(cat_model.feature_names_) if hasattr(cat_model, "feature_names_") else list(X.columns)
        for col in feature_names:
            if col not in X.columns:
                X[col] = 0
        return cat_model.predict_proba(X[feature_names])[:, 1]
    base_temp = calendar.get("max_temp", pd.Series(0, index=calendar.index)).fillna(0)
    anomaly = calendar.get("temp_anomaly_pos_roll7", pd.Series(0, index=calendar.index)).fillna(0)
    days_hot = calendar.get("days_above_50_7", pd.Series(0, index=calendar.index)).fillna(0)
    score = (base_temp / 60.0) + (anomaly / 20.0) + (days_hot / 5.0)
    return _sigmoid(score.to_numpy())


def refresh_predictions_from_files(db: Session) -> Dict[str, int]:
    try:
        supplies = df_utils.read_supplies()
        fires_df = df_utils.read_fires()
        temperature = df_utils.read_temperature()
        weather = df_utils.read_weather()
    except Exception as e:
        raise RuntimeError(f"Failed to read source CSV files: {e}")

    sup_daily = df_utils.make_daily_supplies(supplies)
    temp_daily = df_utils.make_temperature_daily(temperature)
    weather_daily = df_utils.make_weather_daily(weather)
    stack_meta = df_utils.build_stack_metadata(supplies, temperature, fires_df)

    calendar = df_utils.build_calendar(sup_daily, temp_daily, fires_df, weather_daily, stack_meta)
    calendar = calendar.dropna(subset=["date"])
    calendar = df_utils.enrich_and_impute(calendar)
    X, y, stack_ids = df_utils.prepare_features(calendar)

    proba = compute_proba(calendar, X.copy())
    calendar["proba"] = proba
    calendar["risk_flag"] = calendar["proba"] >= MODEL_THRESHOLD

    try:
        for model in (Forecast, ClimatePoint, Metric, Fire, Stack):
            db.query(model).delete()

        fire_records = 0
        for _, row in fires_df.iterrows():
            fire = Fire(
                stack_id=str(row.get("stack_id")),
                start_date=pd.to_datetime(row.get("start_date")).date(),
                end_date=pd.to_datetime(row.get("end_date")).date() if pd.notna(row.get("end_date")) else None,
                report_date=pd.to_datetime(row.get("report_date")).date(),
                weight_t=None if pd.isna(row.get("weight_t")) else float(row.get("weight_t")),
                grade=None if pd.isna(row.get("grade")) else str(row.get("grade")),
                storage_id=None if pd.isna(row.get("storage_id")) else str(row.get("storage_id")),
            )
            db.add(fire)
            fire_records += 1

        storage_map = build_storage_map(temperature, supplies)
        stack_records = 0
        for stack_id, group in calendar.groupby("stack_id"):
            last_row = group.sort_values("date").iloc[-1]
            location = storage_map.get(stack_id, f"Stack {stack_id}")
            stack = Stack(
                id=str(stack_id),
                location=str(location),
                temp=float(last_row.get("max_temp", 0) or 0),
                risk3d=bool(last_row["risk_flag"]),
                probability=float(last_row["proba"]),
                grade=str(last_row.get("grade", "UNK")),
            )
            db.add(stack)
            stack_records += 1

        weather_lookup = weather_daily.set_index("date") if not weather_daily.empty else pd.DataFrame().set_index(pd.Index([]))
        climate_records = 0
        for _, row in temp_daily.iterrows():
            date_ts = pd.to_datetime(row["date"])
            humidity = float(weather_lookup.loc[date_ts, "humidity_mean"]) if date_ts in weather_lookup.index else 0.0
            wind = float(weather_lookup.loc[date_ts, "wind_avg_mean"]) if date_ts in weather_lookup.index else 0.0
            cp = ClimatePoint(
                stack_id=str(row["stack_id"]),
                point_date=date_ts.date(),
                temp=float(row.get("max_temp", 0) or 0),
                humidity=humidity,
                wind=wind,
            )
            db.add(cp)
            climate_records += 1

        forecast_df = calendar[calendar["proba"] >= MODEL_THRESHOLD].copy()
        if forecast_df.empty:
            forecast_df = calendar.nlargest(50, "proba")
        forecast_records = 0
        for _, row in forecast_df.iterrows():
            forecast = Forecast(
                stack_id=str(row["stack_id"]),
                fire_date=pd.to_datetime(row["date"]).date(),
                risk=float(row["proba"]),
                note=f"Model forecast, grade {row.get('grade', 'UNK')}",
            )
            db.add(forecast)
            forecast_records += 1

        metric_records = 0
        for stack_id, group in calendar.groupby("stack_id"):
            y_true = group["target_fire_3d"].astype(int)
            y_pred = (group["proba"] >= MODEL_THRESHOLD).astype(int)
            prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
            status = "ok" if f1 >= 0.5 else "warning"
            metric = Metric(stack_id=str(stack_id), recall=float(rec), precision=float(prec), f1=float(f1), status=status)
            db.add(metric)
            metric_records += 1
        db.commit()
    except Exception:
        db.rollback()
        raise

    return {
        "stacks": stack_records,
        "forecast": forecast_records,
        "climate": climate_records,
        "fires": fire_records,
        "metrics": metric_records,
    }


@app.post("/reset-data")
def reset_data(clear_uploads: bool = True, db: Session = Depends(get_session), username: str = Depends(verify_credentials)):
    """Clear current predictions and reload everything from CSV files."""
    if clear_uploads:
        db.query(UploadHistory).delete()
    summary = refresh_predictions_from_files(db)
    return {"status": "ok", "summary": summary}


# ---------------------- Seed data ---------------------- #
def seed(db: Session) -> None:
    if db.query(Stack).count():
        return

    stacks = [
        Stack(id="A12", location="Yard-1", temp=62, risk3d=True, probability=0.82, grade="D"),
        Stack(id="B14", location="Yard-2", temp=58, risk3d=True, probability=0.74, grade="D"),
        Stack(id="C07", location="Yard-3", temp=46, risk3d=False, probability=0.32, grade="C"),
        Stack(id="D03", location="Yard-1", temp=39, risk3d=False, probability=0.28, grade="B"),
        Stack(id="E22", location="Yard-4", temp=65, risk3d=True, probability=0.88, grade="E"),
        Stack(id="F11", location="Yard-2", temp=42, risk3d=False, probability=0.35, grade="A"),
    ]
    db.add_all(stacks)

    forecasts = [
        Forecast(stack_id="E22", fire_date=dt.date(2025, 11, 23), risk=0.9, note="Temperature > 60C"),
        Forecast(stack_id="E22", fire_date=dt.date(2025, 11, 24), risk=0.82, note="Past overheat"),
        Forecast(stack_id="A12", fire_date=dt.date(2025, 11, 25), risk=0.72, note="Temp growth + wind"),
        Forecast(stack_id="B14", fire_date=dt.date(2025, 11, 25), risk=0.72, note="Temp growth + wind"),
        Forecast(stack_id="A12", fire_date=dt.date(2025, 11, 27), risk=0.55, note="Stabilizing after cooling"),
        Forecast(stack_id="B14", fire_date=dt.date(2025, 11, 29), risk=0.66, note="Overheat > 55C"),
        Forecast(stack_id="C07", fire_date=dt.date(2025, 12, 2), risk=0.4, note="Moderate risk"),
    ]
    db.add_all(forecasts)

    climate_points = [
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 10, 28), temp=44, humidity=64, wind=4),
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 11, 2), temp=47, humidity=62, wind=6),
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 11, 8), temp=53, humidity=58, wind=10),
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 11, 14), temp=59, humidity=55, wind=9),
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 11, 20), temp=63, humidity=49, wind=7),
        ClimatePoint(stack_id="A12", point_date=dt.date(2025, 11, 22), temp=65, humidity=48, wind=11),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 10, 28), temp=38, humidity=68, wind=3),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 11, 2), temp=44, humidity=66, wind=5),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 11, 8), temp=49, humidity=59, wind=6),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 11, 14), temp=55, humidity=53, wind=8),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 11, 20), temp=57, humidity=50, wind=9),
        ClimatePoint(stack_id="B14", point_date=dt.date(2025, 11, 22), temp=58, humidity=51, wind=7),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 10, 28), temp=52, humidity=61, wind=4),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 11, 2), temp=56, humidity=58, wind=5),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 11, 8), temp=60, humidity=54, wind=6),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 11, 14), temp=64, humidity=51, wind=7),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 11, 20), temp=68, humidity=47, wind=10),
        ClimatePoint(stack_id="E22", point_date=dt.date(2025, 11, 22), temp=70, humidity=45, wind=11),
    ]
    db.add_all(climate_points)

    metrics = [
        Metric(stack_id="A12", recall=0.82, precision=0.76, f1=0.79, status="ok"),
        Metric(stack_id="B14", recall=0.78, precision=0.72, f1=0.75, status="ok"),
        Metric(stack_id="E22", recall=0.85, precision=0.8, f1=0.82, status="ok"),
        Metric(stack_id="C07", recall=0.62, precision=0.7, f1=0.66, status="warning"),
        Metric(stack_id="D03", recall=0.9, precision=0.68, f1=0.77, status="ok"),
    ]
    db.add_all(metrics)

    users = [
        User(name="Maria Loginova", email="m.loginova@coalguard", role="operator", status="active"),
        User(name="Ilya Vetrov", email="i.vetrov@coalguard", role="engineer", status="active"),
        User(name="Sofia Bek", email="s.bek@coalguard", role="ds", status="active"),
        User(name="Andrey Stepanov", email="a.stepanov@coalguard", role="admin", status="active"),
    ]
    db.add_all(users)

    uploads = [
        UploadHistory(filename="temperature.csv", status="uploaded", rows=2410, message="Temperature updated"),
        UploadHistory(filename="supplies.csv", status="uploaded", rows=180, message="Found 3 duplicates"),
        UploadHistory(filename="fires.csv", status="error", rows=0, message="stack_id column missing"),
    ]
    db.add_all(uploads)
    
    # Seed fires data
    fires = [
        Fire(stack_id="E22", start_date=dt.date(2025, 11, 23), end_date=dt.date(2025, 11, 25), 
             report_date=dt.date(2025, 11, 24), weight_t=150.5, grade="A1", storage_id="Yard-4"),
        Fire(stack_id="A12", start_date=dt.date(2025, 11, 20), end_date=dt.date(2025, 11, 22),
             report_date=dt.date(2025, 11, 21), weight_t=200.0, grade="A1", storage_id="Yard-1"),
        Fire(stack_id="B14", start_date=dt.date(2025, 11, 15), end_date=dt.date(2025, 11, 17),
             report_date=dt.date(2025, 11, 16), weight_t=180.3, grade="A1", storage_id="Yard-2"),
    ]
    db.add_all(fires)
    db.commit()


# ---------------------- Routes ---------------------- #
@app.on_event("startup")
def startup() -> None:
    Base.metadata.create_all(bind=engine)
    global cat_model, cat_model_run_id
    if mlflow is not None and cat_model_run_id:
        try:
            mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
            cat_model = mlflow.catboost.load_model(f"runs:/{cat_model_run_id}/{CAT_MODEL_ARTIFACT}")
            print(f"Loaded CatBoost model from MLflow run {cat_model_run_id} ({CAT_MODEL_ARTIFACT})")
        except Exception as e:
            cat_model = None
            print(f"Failed to load CatBoost from MLflow: {e}")
    else:
        if not cat_model_run_id:
            print("MLFLOW_RUN_ID not provided; prediction endpoint will be disabled.")
        if mlflow is None:
            print("mlflow not installed; prediction endpoint will be disabled.")
    with SessionLocal() as db:
        try:
            summary = refresh_predictions_from_files(db)
            print(f"Data refreshed from CSV: {summary}")
        except Exception as e:
            print(f"Failed to refresh data from CSV, fallback to demo seed: {e}")
            seed(db)


@app.get("/")
def root() -> dict:
    return {"message": "CoalGuard API", "version": "0.1.0", "docs": "/docs"}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if cat_model is None or cat_model_run_id is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    feature_names = cat_model.feature_names_
    row = {name: payload.features.get(name, 0.0) for name in feature_names}
    df = pd.DataFrame([row])
    risk = float(cat_model.predict_proba(df)[:, 1][0])
    risk_flag = risk >= MODEL_THRESHOLD
    return PredictResponse(
        run_id=cat_model_run_id,
        threshold=MODEL_THRESHOLD,
        risk=risk,
        risk_flag=risk_flag,
        stack_id=payload.stack_id,
    )


@app.get("/stacks", response_model=List[StackOut])
def get_stacks(db: Session = Depends(get_session), username: str = Depends(verify_credentials)):
    stacks = db.query(Stack).order_by(Stack.id).all()
    return stacks


@app.get("/forecast", response_model=List[ForecastOut])
def get_forecast(stack_id: Optional[str] = None, db: Session = Depends(get_session), 
                 username: str = Depends(verify_credentials)):
    query = db.query(Forecast)
    if stack_id:
        query = query.filter(Forecast.stack_id == stack_id)
    grouped = {}
    for f in query.all():
        key = f.fire_date
        entry = grouped.setdefault(key, {"date": key, "risk": 0.0, "stacks": [], "note": f.note})
        entry["risk"] = max(entry["risk"], f.risk)
        entry["note"] = f.note if f.risk >= entry["risk"] else entry["note"]
        entry["stacks"].append(f.stack_id)
    return sorted(grouped.values(), key=lambda x: x["date"])


@app.get("/climate", response_model=List[ClimatePointOut])
def get_climate(stack_id: str, db: Session = Depends(get_session), 
                username: str = Depends(verify_credentials)):
    points = (
        db.query(ClimatePoint)
        .filter(ClimatePoint.stack_id == stack_id)
        .order_by(ClimatePoint.point_date.asc())
        .all()
    )
    if not points:
        raise HTTPException(status_code=404, detail="stack_id not found")
    return points


@app.get("/metrics", response_model=List[MetricOut])
def get_metrics(stack_id: Optional[str] = None, db: Session = Depends(get_session), 
                username: str = Depends(verify_credentials)):
    query = db.query(Metric)
    if stack_id:
        query = query.filter(Metric.stack_id == stack_id)
    results = []
    for m in query.all():
        results.append(
            MetricOut(
                stack_id=m.stack_id,
                forecast=f"Alerts @>{MODEL_THRESHOLD:.2f}",
                actual="Fires within 3 days",
                recall=m.recall,
                precision=m.precision,
                f1=m.f1,
                status=m.status,
            )
        )
    return results


@app.get("/users", response_model=List[UserOut])
def list_users(db: Session = Depends(get_session)):
    return db.query(User).all()


@app.post("/users", response_model=UserOut, status_code=201)
def create_user(payload: UserIn, db: Session = Depends(get_session)):
    if db.query(User).filter(func.lower(User.email) == payload.email.lower()).first():
        raise HTTPException(status_code=400, detail="Email already exists")
    user = User(**payload.dict())
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


@app.post("/upload", response_model=UploadOut, status_code=201)
async def upload_file(file: UploadFile = File(...), db: Session = Depends(get_session), 
                      username: str = Depends(verify_credentials)):
    content = await file.read()
    rows_estimate = max(1, content.count(b"\n"))
    status = "uploaded" if file.filename.lower().endswith(".csv") else "error"
    message = "File accepted and queued" if status == "uploaded" else "CSV expected"

    record = UploadHistory(filename=file.filename, status=status, rows=rows_estimate, message=message)
    db.add(record)
    db.commit()
    db.refresh(record)

    if status == "error":
        return record

    target_name = file.filename
    lname = target_name.lower()
    if "supply" in lname:
        target_name = "supplies.csv"
    elif "temperature" in lname or "temp" in lname:
        target_name = "temperature.csv"
    elif "fire" in lname:
        target_name = "fires.csv"
    elif "weather" in lname and not lname.startswith("weather_data"):
        target_name = f"weather_data_uploaded.csv"

    DATA_PATH.mkdir(parents=True, exist_ok=True)
    (DATA_PATH / target_name).write_bytes(content)

    try:
        summary = refresh_predictions_from_files(db)
        record.status = "processed"
        record.message = (
            f"Loaded into DB: {summary['stacks']} stacks, "
            f"{summary['forecast']} forecast points, {summary['fires']} fires"
        )
    except Exception as e:
        record.status = "error"
        record.message = f"Processing failed: {e}"
    db.add(record)
    db.commit()
    db.refresh(record)
    return record


@app.get("/upload/history", response_model=List[UploadOut])
def upload_history(db: Session = Depends(get_session), username: str = Depends(verify_credentials)):
    return db.query(UploadHistory).order_by(UploadHistory.created_at.desc()).all()


@app.get("/fires", response_model=List[FireOut])
def get_fires(
    start_date: Optional[dt.date] = None,
    end_date: Optional[dt.date] = None,
    stack_id: Optional[str] = None,
    db: Session = Depends(get_session),
    username: str = Depends(verify_credentials)
):
    query = db.query(Fire)
    if stack_id:
        query = query.filter(Fire.stack_id == stack_id)
    if start_date:
        query = query.filter(Fire.start_date >= start_date)
    if end_date:
        query = query.filter(Fire.start_date <= end_date)
    return query.order_by(Fire.start_date.desc()).all()


@app.get("/air-temp-threshold")
def get_air_temp_threshold(username: str = Depends(verify_credentials)):
    return {"threshold": AIR_TEMP_THRESHOLD}
