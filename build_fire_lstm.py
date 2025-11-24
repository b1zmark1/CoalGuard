"""
LSTM pipeline for predicting fire events (target: fire within 3 days).
Includes calendar construction, sparsity reduction (per-stack ffill/bfill),
time-ordered split to avoid leakage, class balancing, and rich validation metrics.
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler


DATA_DIR = Path("Data")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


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
    df = df.dropna(subset=["load_to_storage_date", "stack_id"])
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
    df = df.dropna(subset=["start_date", "stack_id"])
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
    df = df.dropna(subset=["act_date", "stack_id"])
    return df


def read_weather() -> pd.DataFrame:
    frames = []
    for path in sorted(DATA_DIR.glob("weather_data_*.csv")):
        part = pd.read_csv(path)
        part["date"] = pd.to_datetime(part["date"], errors="coerce")
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop(columns=["visibility"], errors="ignore")
    df = df.dropna(subset=["date"])
    return df


# ---------------------- Feature preparation ----------------------
def make_daily_supplies(sup: pd.DataFrame) -> pd.DataFrame:
    sup_daily = (
        sup.groupby(["stack_id", "load_to_storage_date"])
        .agg(to_storage_t=("to_storage_t", "sum"), to_ship_t=("to_ship_t", "sum"))
        .reset_index()
        .rename(columns={"load_to_storage_date": "date"})
    )
    sup_daily["date"] = pd.to_datetime(sup_daily["date"]).dt.floor("D")
    sup_daily["net_load"] = sup_daily["to_storage_t"].fillna(0) - sup_daily["to_ship_t"].fillna(0)
    return sup_daily


def make_temperature_daily(temp: pd.DataFrame) -> pd.DataFrame:
    agg = (
        temp.groupby(["stack_id", "act_date"])
        .agg(max_temp=("max_temp", "max"), mean_temp=("max_temp", "mean"), readings=("max_temp", "count"))
        .reset_index()
        .rename(columns={"act_date": "date"})
    )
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


def build_calendar(
    sup_daily: pd.DataFrame,
    temp_daily: pd.DataFrame,
    fires: pd.DataFrame,
    weather_daily: pd.DataFrame,
) -> pd.DataFrame:
    stacks = sorted(set(sup_daily["stack_id"]) | set(temp_daily["stack_id"]) | set(fires["stack_id"]))
    min_date = min(sup_daily["date"].min(), temp_daily["date"].min(), fires["start_date"].min()).floor("D")
    max_date = max(sup_daily["date"].max(), temp_daily["date"].max(), fires["start_date"].max()).floor("D")

    calendar = pd.MultiIndex.from_product(
        [stacks, pd.date_range(min_date, max_date, freq="D")], names=["stack_id", "date"]
    ).to_frame(index=False)

    df = calendar.merge(sup_daily, on=["stack_id", "date"], how="left")
    df = df.merge(temp_daily, on=["stack_id", "date"], how="left")
    df = df.merge(weather_daily, on="date", how="left")

    df = df.sort_values(["stack_id", "date"])
    df["net_load"] = df["net_load"].fillna(0)
    df["cum_stock"] = df.groupby("stack_id")["net_load"].cumsum()
    for col in ["max_temp", "mean_temp", "to_storage_t", "to_ship_t", "cum_stock"]:
        df[f"{col}_roll7"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())
    for col in ["t_mean", "precipitation_sum", "humidity_mean"]:
        df[f"{col}_roll7"] = df.groupby("stack_id")[col].transform(lambda s: s.rolling(7, min_periods=1).mean())

    df = attach_target(df, fires)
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
        "max_temp_roll7",
        "mean_temp_roll7",
        "to_storage_t_roll7",
        "to_ship_t_roll7",
        "cum_stock_roll7",
    ]
    df[stack_cols] = (
        df.groupby("stack_id")[stack_cols]
        .apply(lambda g: g.ffill().bfill())
        .reset_index(level=0, drop=True)
    )
    df = df.fillna(0)
    return df


# ---------------------- Dataset / Model ----------------------
class SequenceDataset(Dataset):
    def __init__(self, sequences: List[np.ndarray], labels: List[int]):
        self.sequences = sequences
        self.labels = labels

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = torch.tensor(self.sequences[idx], dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        return x, y


class SimpleLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.fc(last)
        return logits.squeeze(-1)


def make_sequences(df: pd.DataFrame, seq_len: int = 14):
    feature_cols = [
        c
        for c in df.columns
        if c not in {"stack_id", "date", "fire_date", "target_fire_3d", "days_to_fire"}
        and df[c].dtype != "O"
    ]
    df_features = df[["stack_id", "date"] + feature_cols + ["target_fire_3d"]].copy()
    df_features[feature_cols] = df_features[feature_cols].fillna(0)

    sequences: List[np.ndarray] = []
    labels: List[int] = []
    end_dates: List[pd.Timestamp] = []
    for _, group in df_features.groupby("stack_id"):
        g = group.sort_values("date")
        feats = g[feature_cols].values
        targets = g["target_fire_3d"].values
        dates = g["date"].values
        if len(g) < seq_len:
            continue
        for i in range(seq_len, len(g)):
            sequences.append(feats[i - seq_len : i])
            labels.append(int(targets[i]))
            end_dates.append(pd.to_datetime(dates[i]))
    return sequences, labels, end_dates, feature_cols


def train_lstm(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    pos_weight: float,
    epochs: int = 20,
    lr: float = 1e-3,
) -> None:
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=DEVICE))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.to(DEVICE)
    final_metrics = {}

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
        train_loss = total_loss / len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        y_true, y_prob = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                logits = model(xb)
                loss = criterion(logits, yb)
                val_loss += loss.item() * len(xb)
                probs = torch.sigmoid(logits)
                y_true.extend(yb.cpu().numpy().tolist())
                y_prob.extend(probs.cpu().numpy().tolist())
        val_loss /= len(val_loader.dataset)
        y_true_arr = np.array(y_true)
        y_prob_arr = np.array(y_prob)
        y_pred_arr = (y_prob_arr >= 0.5).astype(int)
        acc = accuracy_score(y_true_arr, y_pred_arr)
        prec = precision_score(y_true_arr, y_pred_arr, zero_division=0)
        rec = recall_score(y_true_arr, y_pred_arr, zero_division=0)
        f1 = f1_score(y_true_arr, y_pred_arr, zero_division=0)
        auc = roc_auc_score(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else float("nan")
        pr_auc = average_precision_score(y_true_arr, y_prob_arr) if len(np.unique(y_true_arr)) > 1 else float("nan")
        cm = confusion_matrix(y_true_arr, y_pred_arr).tolist()
        final_metrics = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "ACC": acc,
            "PREC": prec,
            "REC": rec,
            "F1": f1,
            "AUC": auc,
            "PRAUC": pr_auc,
            "CM": cm,
        }
        print(
            f"Epoch {epoch+1}: train_loss={train_loss:.4f} "
            f"val_loss={val_loss:.4f} ACC={acc:.4f} PREC={prec:.3f} "
            f"REC={rec:.3f} F1={f1:.3f} AUC={auc:.3f} PRAUC={pr_auc:.3f} "
            f"Confusion matrix: {cm}"
        )
    if final_metrics:
        print(
            "\nFinal metrics: "
            f"train_loss={final_metrics['train_loss']:.4f} "
            f"val_loss={final_metrics['val_loss']:.4f} "
            f"ACC={final_metrics['ACC']:.4f} PREC={final_metrics['PREC']:.3f} "
            f"REC={final_metrics['REC']:.3f} F1={final_metrics['F1']:.3f} "
            f"AUC={final_metrics['AUC']:.3f} PRAUC={final_metrics['PRAUC']:.3f} "
            f"Confusion matrix: {final_metrics['CM']}"
        )


def main() -> None:
    supplies = read_supplies()
    fires = read_fires()
    temperature = read_temperature()
    weather = read_weather()

    sup_daily = make_daily_supplies(supplies)
    temp_daily = make_temperature_daily(temperature)
    weather_daily = make_weather_daily(weather)

    calendar = build_calendar(sup_daily, temp_daily, fires, weather_daily)
    calendar = calendar.dropna(subset=["date"])
    calendar = enrich_and_impute(calendar)

    sequences, labels, end_dates, feature_cols = make_sequences(calendar, seq_len=14)
    if not sequences:
        raise RuntimeError("No sequences built for LSTM training.")

    seq_df = pd.DataFrame({"idx": range(len(sequences)), "end_date": end_dates})
    seq_df = seq_df.sort_values("end_date")
    ordered_indices = seq_df["idx"].tolist()
    sequences = [sequences[i] for i in ordered_indices]
    labels = [labels[i] for i in ordered_indices]

    tscv = TimeSeriesSplit(n_splits=5)
    splits = list(tscv.split(sequences))
    train_idx, val_idx = splits[-1]

    scaler = StandardScaler()
    train_flat = np.vstack([sequences[i] for i in train_idx]).reshape(-1, len(feature_cols))
    scaler.fit(train_flat)
    sequences = [scaler.transform(seq.reshape(-1, len(feature_cols))).reshape(seq.shape) for seq in sequences]

    train_ds = SequenceDataset([sequences[i] for i in train_idx], [labels[i] for i in train_idx])
    val_ds = SequenceDataset([sequences[i] for i in val_idx], [labels[i] for i in val_idx])

    # balance positives in sampler and loss
    class_counts = np.bincount(train_ds.labels)
    pos_weight = (class_counts[0] / class_counts[1]) if len(class_counts) > 1 and class_counts[1] > 0 else 1.0
    sample_weights = [pos_weight if lbl == 1 else 1.0 for lbl in train_ds.labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=64, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = SimpleLSTM(input_dim=len(feature_cols), hidden_dim=64)
    train_lstm(model, train_loader, val_loader, pos_weight=pos_weight, epochs=20, lr=1e-3)


if __name__ == "__main__":
    main()
