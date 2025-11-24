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
from typing import List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, Field
from secrets import compare_digest
from sqlalchemy import Boolean, Column, Date, DateTime as SATime, Float, ForeignKey, Integer, String, create_engine, func
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker
import pandas as pd
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None  # type: ignore
try:
    import mlflow
    import mlflow.catboost
except ImportError:
    mlflow = None  # type: ignore

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "db.sqlite3"
DATABASE_URL = f"sqlite:///{DB_PATH}"
CAT_MODEL_RUN_ID = os.getenv("MLFLOW_RUN_ID", "34214489d900447da36aee79bfa0880f")
CAT_MODEL_ARTIFACT = os.getenv("MLFLOW_ARTIFACT_PATH", "cat_model")
MODEL_THRESHOLD = float(os.getenv("MODEL_THRESHOLD", "0.5"))
AIR_TEMP_THRESHOLD = float(os.getenv("AIR_TEMP_THRESHOLD", "50.0"))  # Порог температуры воздуха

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
    with SessionLocal() as db:
        seed(db)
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
def get_metrics(stack_id: Optional[str] = None, db: Session = Depends(get_session)):
    query = db.query(Metric)
    if stack_id:
        query = query.filter(Metric.stack_id == stack_id)
    results = []
    for m in query.all():
        results.append(
            MetricOut(
                stack_id=m.stack_id,
                forecast="Да" if m.f1 >= 0.5 else "Нет",
                actual="Да",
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
    status = "uploaded" if file.filename.endswith(".csv") else "error"
    message = "File accepted and queued" if status == "uploaded" else "CSV expected"
    record = UploadHistory(filename=file.filename, status=status, rows=rows_estimate, message=message)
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
