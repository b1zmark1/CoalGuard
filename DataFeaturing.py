"""
Data preparation utilities for fire prediction models.
Builds per-stack daily calendar, attaches targets, and encodes features.
"""

import glob
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


DATA_DIR = Path("Data")


# ---------------------- Helpers ---------------------- #
def drop_stack_zero(df: pd.DataFrame, col: str = "stack_id") -> pd.DataFrame:
    """Remove rows where stack id is zero-like to avoid dummy stacks."""
    mask = df[col].astype(str) != "0"
    return df.loc[mask].copy()


def most_frequent(series: pd.Series):
    series = series.dropna()
    return series.mode().iloc[0] if not series.empty else np.nan


def normalize_grade(series: pd.Series) -> pd.Series:
    base = series.astype(str).str.upper().str.extract(r"([A-Z�?-��0-9]+)", expand=False)
    return base.fillna("UNK")


# ---------------------- Data loading ---------------------- #
def read_supplies() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "supplies.csv", encoding="cp1251")
    # Some files carry broken codepage bytes; set column names by position to avoid KeyErrors.
    df.columns = [
        "load_to_storage_date",
        "grade",
        "stack_id",
        "load_to_ship_date",
        "to_storage_t",
        "to_ship_t",
        "storage_id",
    ]
    for col in ["load_to_storage_date", "load_to_ship_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce").dt.floor("D")
    df["stack_id"] = df["stack_id"].astype(str)
    df["storage_id"] = df["storage_id"].astype(str)
    df["grade"] = normalize_grade(df["grade"])
    df = df.dropna(subset=["load_to_storage_date", "stack_id"])
    df = drop_stack_zero(df)
    return df


def read_fires() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "fires.csv", encoding="cp1251")
    df.columns = [
        "report_date",
        "grade",
        "weight_t",
        "storage_id",
        "start_date",
        "end_date",
        "stack_start_date",
        "stack_id",
    ]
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
    df.columns = [
        "storage_id",
        "stack_id",
        "grade",
        "max_temp",
        "picket",
        "act_date",
        "shift",
    ]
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


# ---------------------- Feature preparation ---------------------- #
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
    df_out["target_fire_3d"] = df_out["days_to_fire"].between(0, 2).astype(int)
    df_out.loc[df_out["fire_date"].isna(), "target_fire_3d"] = 0
    return df_out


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

    # Seasonality
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["sin_doy"] = np.sin(2 * np.pi * df["dayofyear"] / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * df["dayofyear"] / 365.25)

    # Thermal dynamics (no leakage: only past/current values)
    g = df.groupby("stack_id")
    df["temp_delta1"] = g["max_temp"].diff()
    df["temp_delta3"] = g["max_temp_roll3"].diff()
    df["temp_accel"] = g["temp_delta1"].diff()
    df["temp_anomaly"] = df["mean_temp"] - df["t_mean"]
    df["temp_anomaly_pos"] = df["temp_anomaly"].clip(lower=0)
    df["temp_anomaly_pos_roll7"] = g["temp_anomaly_pos"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    df["temp_anomaly_pos_roll14"] = g["temp_anomaly_pos"].transform(lambda s: s.rolling(14, min_periods=1).sum())
    # Keep only key temperature signals to reduce redundancy
    for thr in (50,):
        df[f"days_above_{thr}_7"] = g["max_temp"].transform(lambda s: (s > thr).rolling(7, min_periods=1).sum())
        df[f"days_above_{thr}_14"] = g["max_temp"].transform(lambda s: (s > thr).rolling(14, min_periods=1).sum())
    df["max_temp_roll14"] = g["max_temp"].transform(lambda s: s.rolling(14, min_periods=1).max())

    # Operational recency
    df["last_load_date"] = (
        df.groupby("stack_id", group_keys=False)["date"]
        .apply(lambda s: s.where(df.loc[s.index, "to_storage_t"].fillna(0) > 0))
        .groupby(df["stack_id"])
        .ffill()
    )
    df["last_ship_date"] = (
        df.groupby("stack_id", group_keys=False)["date"]
        .apply(lambda s: s.where(df.loc[s.index, "to_ship_t"].fillna(0) > 0))
        .groupby(df["stack_id"])
        .ffill()
    )
    df["last_move_date"] = (
        df.groupby("stack_id", group_keys=False)["date"]
        .apply(
            lambda s: s.where(
                (df.loc[s.index, "to_storage_t"].fillna(0) > 0) | (df.loc[s.index, "to_ship_t"].fillna(0) > 0)
            )
        )
        .groupby(df["stack_id"])
        .ffill()
    )
    df["days_since_load"] = (df["date"] - df["last_load_date"]).dt.days
    df["days_since_ship"] = (df["date"] - df["last_ship_date"]).dt.days
    df["days_since_move"] = (df["date"] - df["last_move_date"]).dt.days

    # Picket stability
    df["picket_change"] = g["picket_mode"].apply(lambda s: s.ne(s.shift()).astype(int) if "picket_mode" in s else 0)
    df["picket_change_roll7"] = g["picket_change"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["picket_obs_freq"] = g["readings"].transform(lambda s: s.rolling(7, min_periods=1).mean())
    df["last_reading_date"] = (
        df.groupby("stack_id", group_keys=False)["date"]
        .apply(lambda s: s.where(df.loc[s.index, "readings"].fillna(0) > 0))
        .groupby(df["stack_id"])
        .ffill()
    )
    df["days_since_reading"] = (df["date"] - df["last_reading_date"]).dt.days
    def hottest_pick(series):
        if series["max_temp"].notna().any():
            idx = series["max_temp"].idxmax()
            return series.loc[idx, "picket_mode"]
        return np.nan
    df["hottest_picket"] = g.apply(hottest_pick)

    # Cleanup helper date columns (keep durations)
    df = df.drop(columns=["last_load_date", "last_ship_date", "last_move_date", "last_reading_date"])

    df = attach_target(df, fires)
    return df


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
        "max_temp_roll14",
        "mean_temp_roll3",
        "mean_temp_roll7",
        "to_storage_t_roll3",
        "to_storage_t_roll7",
        "to_ship_t_roll3",
        "to_ship_t_roll7",
        "cum_stock_roll3",
        "cum_stock_roll7",
        "temp_delta1",
        "temp_delta3",
        "temp_accel",
        "temp_anomaly",
        "temp_anomaly_pos",
        "temp_anomaly_pos_roll7",
        "temp_anomaly_pos_roll14",
        "days_since_load",
        "days_since_ship",
        "days_since_move",
        "picket_change_roll7",
        "picket_obs_freq",
        "days_since_reading",
        "days_above_50_7",
        "days_above_50_14",
    ]
    df[stack_cols] = (
        df.groupby("stack_id")[stack_cols].apply(lambda g: g.ffill().bfill()).reset_index(level=0, drop=True)
    )
    numeric_cols = df.select_dtypes(exclude="object").columns
    df[numeric_cols] = df[numeric_cols].fillna(0)
    df["picket_mode"] = df["picket_mode"].fillna("UNK") if "picket_mode" in df else "UNK"
    df["grade"] = df["grade"].fillna("UNK") if "grade" in df else "UNK"
    df["hottest_picket"] = df["hottest_picket"].fillna("UNK") if "hottest_picket" in df else "UNK"
    df["picket_mode"] = df["picket_mode"].fillna("UNK") if "picket_mode" in df else "UNK"
    df["grade"] = df["grade"].fillna("UNK") if "grade" in df else "UNK"
    return df


def prepare_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Encode categorical features and return X, y, and stack ids for splitting."""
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
    stack_ids = df["stack_id"]
    return X, y, stack_ids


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


def print_top_correlations(X: pd.DataFrame, y: pd.Series, top_n: int = 15) -> None:
    corr_with_target = pd.concat([X, y.rename("target")], axis=1).corr()["target"].drop("target")
    corr_with_target = corr_with_target.dropna()
    top_features = corr_with_target.abs().sort_values(ascending=False).head(top_n).index
    print("\nTop correlations with target_fire_3d:")
    print(corr_with_target.loc[top_features].sort_values(ascending=False).to_string())
    print("\nCorrelation matrix for top features:")
    print(X[top_features].corr().round(2))


def build_full_calendar() -> pd.DataFrame:
    """Convenience helper to read raw data and return cleaned calendar."""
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
    return calendar
