"""
CatBoost pipeline for predicting fire events (target: fire within 3 days).
Includes calendar construction, per-stack ffill/bfill to reduce sparsity,
time-ordered split via TimeSeriesSplit to avoid leakage, and class weighting.
"""

import glob
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("Data")


def drop_stack_zero(df: pd.DataFrame, col: str = "stack_id") -> pd.DataFrame:
    """Remove rows where stack id is zero-like to avoid dummy stacks."""
    mask = df[col].astype(str) != "0"
    return df.loc[mask].copy()


def most_frequent(series: pd.Series) -> str:
    series = series.dropna()
    return series.mode().iloc[0] if not series.empty else np.nan


# ---------------------- Data loading ----------------------
def read_supplies() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "supplies.csv", encoding="utf-8")
    df = df.rename(
        columns={
            "ВыгрузкаНаСклад": "load_to_storage_date",
            "Наим. ЕТСНГ": "grade",
            "Штабель": "stack_id",
            "ПогрузкаНаСудно": "load_to_ship_date",
            "На склад, тн": "to_storage_t",
            "На судно, тн": "to_ship_t",
            "Склад": "storage_id",
        }
    )
    for col in ["load_to_storage_date", "load_to_ship_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.floor("D")
    df["stack_id"] = df["stack_id"].astype(str)
    df["storage_id"] = df["storage_id"].astype(str)
    df["grade"] = normalize_grade(df["grade"])
    df = df.dropna(subset=["load_to_storage_date", "stack_id"])
    df = drop_stack_zero(df)
    return df


def read_fires() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fires.csv", encoding="utf-8")
    df = df.rename(
        columns={
            "Дата составления": "report_date",
            "Груз": "grade",
            "Вес по акту, тн": "weight_t",
            "Склад": "storage_id",
            "Дата начала": "start_date",
            "Дата оконч.": "end_date",
            "Нач.форм.штабеля": "stack_start_date",
            "Штабель": "stack_id",
        }
    )
    for col in ["report_date", "start_date", "end_date", "stack_start_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.floor("D")
    mask = (df["end_date"].notna()) & (df["start_date"].notna()) & (df["end_date"] < df["start_date"])
    df.loc[mask, ["start_date", "end_date"]] = df.loc[mask, ["end_date", "start_date"]].values
    df["stack_id"] = df["stack_id"].astype(str)
    df["storage_id"] = df["storage_id"].astype(str)
    df["grade"] = normalize_grade(df["grade"])
    df = df.dropna(subset=["start_date", "stack_id"])
    df = drop_stack_zero(df)
    return df


def read_temperature() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "temperature.csv", encoding="utf-8")
    df = df.rename(
        columns={
            "Склад": "storage_id",
            "Штабель": "stack_id",
            "Марка": "grade",
            "Максимальная температура": "max_temp",
            "Пикет": "picket",
            "Дата акта": "act_date",
            "Смена": "shift",
        }
    )
    df["act_date"] = pd.to_datetime(df["act_date"], errors="coerce").dt.floor("D")
    df["stack_id"] = df["stack_id"].astype(str)
    df["storage_id"] = df["storage_id"].astype(str)
    df["grade"] = normalize_grade(df["grade"])
    df["picket"] = df["picket"].astype(str)
    df = df.dropna(subset=["act_date", "stack_id"])
    df = drop_stack_zero(df)
    return df


def read_weather() -> pd.DataFrame:
    frames = []
    for path in glob.glob(str(DATA_DIR / "weather_data_*.csv")):
        part = pd.read_csv(path)
        part["date"] = pd.to_datetime(part["date"], errors="coerce")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["visibility"], errors="ignore")
    df = df.dropna(subset=["date"])
    return df


# ---------------------- Feature preparation ----------------------
def normalize_grade(series: pd.Series) -> pd.Series:
    base = series.astype(str).str.upper().str.extract(r"([A-ZА-Я0-9]+)", expand=False)
    return base.fillna("UNK")


def make_daily_supplies(sup: pd.DataFrame) -> pd.DataFrame:
    sup_daily = (
        sup.groupby(["stack_id", "load_to_storage_date"])
        .agg(
            to_storage_t=("to_storage_t", "sum"),
            to_ship_t=("to_ship_t", "sum"),
            grade=("grade", most_frequent),
        )
        .reset_index()
        .rename(columns={"load_to_storage_date": "date"})
    )
    sup_daily["net_load"] = sup_daily["to_storage_t"].fillna(0) - sup_daily["to_ship_t"].fillna(0)
    sup_daily["stack_id"] = sup_daily["stack_id"].astype(str)
    sup_daily["date"] = pd.to_datetime(sup_daily["date"]).dt.floor("D")
    return sup_daily


def make_temperature_daily(temp: pd.DataFrame) -> pd.DataFrame:
    agg = (
        temp.groupby(["stack_id", "act_date"])
        .agg(
            max_temp=("max_temp", "max"),
            mean_temp=("max_temp", "mean"),
            readings=("max_temp", "count"),
            picket_mode=("picket", most_frequent),
            grade=("grade", most_frequent),
        )
        .reset_index()
        .rename(columns={"act_date": "date"})
    )
    agg["stack_id"] = agg["stack_id"].astype(str)
    agg["date"] = pd.to_datetime(agg["date"]).dt.floor("D")
    return agg


def make_weather_daily(weather: pd.DataFrame) -> pd.DataFrame:
    weather["date_only"] = weather["date"].dt.floor("D")
    agg = (
        weather.groupby("date_only")
        .agg(
            t_mean=("t", "mean"),
            t_max=("t", "max"),
            humidity_mean=("humidity", "mean"),
            precipitation_sum=("precipitation", "sum"),
            wind_avg_mean=("v_avg", "mean"),
            wind_max_max=("v_max", "max"),
            cloudcover_mean=("cloudcover", "mean"),
        )
        .reset_index()
        .rename(columns={"date_only": "date"})
    )
    agg["date"] = pd.to_datetime(agg["date"]).dt.floor("D")
    return agg


def build_stack_metadata(supplies: pd.DataFrame, temperature: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    grade_frames = [
        supplies[["stack_id", "grade"]],
        temperature[["stack_id", "grade"]],
        fires[["stack_id", "grade"]],
    ]
    grade_df = pd.concat(grade_frames, ignore_index=True)
    grade_df = drop_stack_zero(grade_df).dropna(subset=["stack_id"])
    meta = (
        grade_df.groupby("stack_id")["grade"]
        .agg(most_frequent)
        .reset_index()
        .rename(columns={"grade": "grade_static"})
    )
    return meta


def build_calendar(
    sup_daily: pd.DataFrame,
    temp_daily: pd.DataFrame,
    fires: pd.DataFrame,
    weather_daily: pd.DataFrame,
    stack_meta: pd.DataFrame,
) -> pd.DataFrame:
    stacks = sorted(set(sup_daily["stack_id"]) | set(temp_daily["stack_id"]) | set(fires["stack_id"]))
    stacks = [s for s in stacks if s != "0"]
    min_date = min(sup_daily["date"].min(), temp_daily["date"].min(), fires["start_date"].min()).floor("D")
    max_date = max(sup_daily["date"].max(), temp_daily["date"].max(), fires["start_date"].max()).floor("D")
    calendar = pd.MultiIndex.from_product(
        [stacks, pd.date_range(min_date, max_date, freq="D")], names=["stack_id", "date"]
    ).to_frame(index=False)

    df = calendar.merge(sup_daily, on=["stack_id", "date"], how="left")
    df = df.merge(temp_daily, on=["stack_id", "date"], how="left")
    df = df.merge(weather_daily, on="date", how="left")
    df = df.merge(stack_meta, on="stack_id", how="left")

    df = df.sort_values(["stack_id", "date"])
    df["net_load"] = df["net_load"].fillna(0)
    df["cum_stock"] = df.groupby("stack_id")["net_load"].cumsum()
    for col in ["max_temp", "mean_temp", "to_storage_t", "to_ship_t", "cum_stock"]:
        df[f"{col}_roll3"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_roll7"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())
    for col in ["t_mean", "precipitation_sum", "humidity_mean"]:
        df[f"{col}_roll3"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(3, min_periods=1).mean())
        df[f"{col}_roll7"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())

    grade_cols = [c for c in df.columns if c.startswith("grade")]
    if grade_cols:
        df["grade"] = df[grade_cols].bfill(axis=1).iloc[:, 0]
        df = df.drop(columns=[c for c in grade_cols if c != "grade"])
        df["grade"] = df.groupby("stack_id")["grade"].transform(lambda s: s.ffill().bfill())
    if "picket_mode" in df.columns:
        df["picket_mode"] = df.groupby("stack_id")["picket_mode"].transform(lambda s: s.ffill().bfill())

    df = attach_target(df, fires)
    print("Build calendar")
    print (df.info())
    print(df.describe())
    print(f"ДНЕЙ ЗА 3 ДНЯ ДО ПОЖАРА: {df[df['target_fire_3d'] == 1].count()}")
    return df


def attach_target(df: pd.DataFrame, fires: pd.DataFrame) -> pd.DataFrame:
    fire_dates = (
        fires[["stack_id", "start_date"]]
        .rename(columns={"start_date": "fire_date"})
        .dropna(subset=["fire_date"])
        .assign(fire_date=lambda x: x["fire_date"].dt.floor("D"))
    )
    df = df.sort_values(["stack_id", "date"]).reset_index(drop=False)

    result_rows: List[pd.DataFrame] = []
    for stack_id, g in df.groupby("stack_id", sort=False):
        left = g.sort_values("date")
        right = fire_dates[fire_dates["stack_id"] == stack_id].sort_values("fire_date")
        merged = pd.merge_asof(
            left,
            right,
            left_on="date",
            right_on="fire_date",
            by="stack_id",
            direction="forward",
            allow_exact_matches=True,
        )
        result_rows.append(merged)

    df_out = pd.concat(result_rows, ignore_index=True)
    if "stack_id_y" in df_out.columns:
        df_out = df_out.drop(columns=["stack_id_y"]).rename(columns={"stack_id_x": "stack_id"})
    df_out = df_out.sort_values("index").drop(columns=["index"])
    df_out["days_to_fire"] = (df_out["fire_date"] - df_out["date"]).dt.days
    df_out["target_fire_3d"] = df_out["days_to_fire"].between(0, 3).astype(int)
    df_out.loc[df_out["fire_date"].isna(), "target_fire_3d"] = 0
    return df_out


def enrich_and_impute(df: pd.DataFrame) -> pd.DataFrame:
    """Fill sparse stack features forward/backward to reduce NaNs."""
    df = df.sort_values(["stack_id", "date"])
    stack_cols = [
        "to_storage_t",
        "to_ship_t",
        "net_load",
        "max_temp",
        "mean_temp",
        "readings",
        "cum_stock",
        "max_temp_roll3",
        "max_temp_roll7",
        "mean_temp_roll3",
        "mean_temp_roll7",
        "to_storage_t_roll3",
        "to_storage_t_roll7",
        "to_ship_t_roll3",
        "to_ship_t_roll7",
        "cum_stock_roll3",
        "cum_stock_roll7",
    ]
    df[stack_cols] = (
        df.groupby("stack_id")[stack_cols].apply(lambda g: g.ffill().bfill()).reset_index(level=0, drop=True)
    )
    numeric_cols = df.select_dtypes(exclude="object").columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    df.to_csv("Data/EnrichDataset.csv")
    return df


def compute_sample_weights(y: pd.Series) -> Tuple[np.ndarray, float]:
    counts = np.bincount(y)
    if len(counts) > 1 and counts[1] > 0:
        pos_weight = counts[0] / counts[1]
    else:
        pos_weight = 1.0
    weights = np.where(y == 1, pos_weight, 1.0).astype(float)
    return weights, pos_weight


def print_top_correlations(X: pd.DataFrame, y: pd.Series, top_n: int = 15) -> None:
    corr_with_target = pd.concat([X, y.rename("target")], axis=1).corr()["target"].drop("target")
    corr_with_target = corr_with_target.dropna()
    top_features = corr_with_target.abs().sort_values(ascending=False).head(top_n).index
    print("\nTop correlations with target_fire_3d:")
    print(corr_with_target.loc[top_features].sort_values(ascending=False).to_string())
    print("\nCorrelation matrix for top features:")
    print(X[top_features].corr().round(2))


# ---------------------- Model prep ----------------------
def prepare_training_df(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    df = df.copy()
    categorical_cols = [
        c for c in df.select_dtypes(include="object").columns if c not in {"stack_id", "date", "fire_date"}
    ]
    for col in categorical_cols:
        df[f"{col}_code"] = df[col].astype("category").cat.codes

    feature_cols = [
        c
        for c in df.columns
        if c
        not in {
            "stack_id",
            "date",
            "fire_date",
            "target_fire_3d",
            "days_to_fire",
        }
        and df[c].dtype != "O"
    ]
    X = df[feature_cols].fillna(0)
    y = df["target_fire_3d"].astype(int)
    return X, y


def per_stack_time_split(df: pd.DataFrame, train_fraction: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """Hold out the latest fraction of each stack's timeline for validation."""
    df = df.sort_values(["stack_id", "date"])
    train_idx: List[int] = []
    val_idx: List[int] = []
    for stack_id, g in df.groupby("stack_id"):
        if len(g) < 2:
            train_idx.extend(g.index.tolist())
            continue
        cutoff = max(1, min(len(g) - 1, int(len(g) * train_fraction)))
        train_idx.extend(g.iloc[:cutoff].index.tolist())
        val_idx.extend(g.iloc[cutoff:].index.tolist())
    return np.array(train_idx), np.array(val_idx)


def scale_features(X_train: pd.DataFrame, X_val: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, StandardScaler]:
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    return X_train_scaled, X_val_scaled, scaler


def train_catboost(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_val: np.ndarray,
    y_val: pd.Series,
    sample_weights: np.ndarray,
) -> CatBoostClassifier:
    model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=6,
        loss_function="Logloss",
        eval_metric="PRAUC",
        l2_leaf_reg=3.0,
        random_strength=0.5,
        verbose=50,
    )
    model.fit(X_train, y_train, sample_weight=sample_weights, eval_set=(X_val, y_val))
    return model


def main() -> None:
    supplies = read_supplies()
    fires = read_fires()
    temperature = read_temperature()
    weather = read_weather()
    stack_meta = build_stack_metadata(supplies, temperature, fires)

    sup_daily = make_daily_supplies(supplies)
    temp_daily = make_temperature_daily(temperature)
    weather_daily = make_weather_daily(weather)

    calendar = build_calendar(sup_daily, temp_daily, fires, weather_daily, stack_meta)
    calendar = calendar.dropna(subset=["date"])
    calendar = enrich_and_impute(calendar)

    X, y = prepare_training_df(calendar)
    print_top_correlations(X, y, top_n=15)

    train_idx, val_idx = per_stack_time_split(calendar, train_fraction=0.8)
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx], y.loc[val_idx]

    X_train_scaled, X_val_scaled, _ = scale_features(X_train, X_val)

    sample_weights, pos_weight = compute_sample_weights(y_train.values)

    model = train_catboost(X_train_scaled, y_train, X_val_scaled, y_val, sample_weights=sample_weights)

    y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
    # threshold optimization on validation to handle imbalance
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_pred_proba)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.nanargmax(f1_scores)
    best_thresh = thresholds[max(best_idx - 1, 0)] if best_idx < len(thresholds) else 0.5
    y_pred = (y_pred_proba >= best_thresh).astype(int)

    print(f"Train positives: {int(y_train.sum())}, Val positives: {int(y_val.sum())}, pos_weight={pos_weight:.1f}")
    print(f"Validation ROC-AUC: {roc_auc_score(y_val, y_pred_proba):.3f}")
    print(f"Best threshold by F1: {best_thresh:.3f}")
    print(classification_report(y_val, y_pred, digits=3))


if __name__ == "__main__":
    main()
