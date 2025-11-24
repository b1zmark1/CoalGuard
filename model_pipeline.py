"""
Model training pipeline for fire prediction.
Uses data prep from DataFeaturing and trains CatBoost, RandomForest, XGBoost
with per-stack time-aware validation and grid search for tree ensembles.
"""

from typing import Dict, Iterable, Tuple, List, Optional
import pandas as pd
import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.model_selection import HalvingRandomSearchCV
from xgboost import XGBClassifier

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
try:
    import umap  # type: ignore
except ImportError:
    umap = None

try:
    import mlflow
    import mlflow.catboost
except ImportError:
    mlflow = None  # type: ignore

from DataFeaturing import (
    build_full_calendar,
    per_stack_time_split,
    prepare_features,
    print_top_correlations,
)

USE_UMAP = True # set True to enable dimensionality reduction before RF/XGBoost
UMAP_COMPONENTS = 15
UMAP_NEIGHBORS = 30
UMAP_MIN_DIST = 0.1
CORR_THRESHOLD = 0.995  # drop highly correlated features above this
FN_PENALTY = 3.0  # how much сильнее штрафуем пропуск пожара (веса/порог)
BETA_THRESHOLD = 2.0  # F-beta для выбора порога (bias to recall)
POS_OVERSAMPLE = 5  # how many times to duplicate positive samples in train
MLFLOW_TRACKING_URI = "mlruns"  # local dir; override with env MLFLOW_TRACKING_URI for remote


def compute_sample_weights(y: np.ndarray, penalty: float = 1.0) -> Tuple[np.ndarray, float]:
    counts = np.bincount(y)
    if len(counts) > 1 and counts[1] > 0:
        pos_weight = counts[0] / counts[1]
    else:
        pos_weight = 1.0
    pos_weight *= penalty
    weights = np.where(y == 1, pos_weight, 1.0).astype(float)
    return weights, pos_weight


def best_threshold_by_f1(y_true, y_proba, beta: float = 1.0) -> Tuple[float, np.ndarray]:
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_proba)
    beta_sq = beta ** 2
    f_scores = (1 + beta_sq) * (precisions * recalls) / (beta_sq * precisions + recalls + 1e-9)
    best_idx = int(np.nanargmax(f_scores))
    best_thresh = thresholds[max(best_idx - 1, 0)] if best_idx < len(thresholds) else 0.5
    y_pred = (y_proba >= best_thresh).astype(int)
    return best_thresh, y_pred


def report_model(name: str, y_val, y_proba, beta: float = 1.0) -> None:
    best_thresh, y_pred = best_threshold_by_f1(y_val, y_proba, beta=beta)
    print(f"\n=== {name} ===")
    print(f"Validation ROC-AUC: {roc_auc_score(y_val, y_proba):.3f}")
    print(f"Best threshold by F1: {best_thresh:.3f}")
    print(classification_report(y_val, y_pred, digits=3))
    return best_thresh


def threshold_table(y_true, y_proba, days_to_fire, window: int = 2, betas=(1.0, 2.0)):
    percentiles = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    thresholds = sorted(set(np.percentile(y_proba, percentiles).tolist() + [0.5]))
    print("\nThreshold table (precision/recall/Fbeta, hit@±{}d):".format(window))
    header = "thr\tprec\trec\t" + "\t".join([f"F{int(b)}" for b in betas]) + "\thit@±{}d".format(window)
    print(header)
    pos_window = (days_to_fire.abs() <= window) if days_to_fire.isna().sum() == 0 else (days_to_fire <= window)
    pos_window_cnt = max(1, pos_window.sum())
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()
        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f_scores = []
        for b in betas:
            b2 = b * b
            f_scores.append((1 + b2) * prec * rec / (b2 * prec + rec + 1e-9))
        hit = ((y_pred == 1) & pos_window).sum() / pos_window_cnt
        print(f"{thr:.3f}\t{prec:.3f}\t{rec:.3f}\t" + "\t".join(f"{f:.3f}" for f in f_scores) + f"\t{hit:.3f}")


def best_hit_threshold(y_true, y_proba, days_to_fire, target_hit: float = 0.7, window: int = 2):
    percentiles = [5, 10, 20, 30, 40, 50, 60, 70, 80, 90]
    thresholds = sorted(set(np.percentile(y_proba, percentiles).tolist() + [0.5]))
    pos_window = (days_to_fire.abs() <= window) if days_to_fire.isna().sum() == 0 else (days_to_fire <= window)
    pos_window_cnt = max(1, pos_window.sum())
    best_thr = thresholds[0]
    best_hit = 0
    for thr in thresholds:
        y_pred = (y_proba >= thr).astype(int)
        hit = ((y_pred == 1) & pos_window).sum() / pos_window_cnt
        if hit >= target_hit and hit >= best_hit:
            best_hit = hit
            best_thr = thr
    return best_thr, best_hit


def log_catboost_to_mlflow(
    model: CatBoostClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    y_proba: np.ndarray,
    best_thr: float,
    hit_at_2d: float,
    run_name: str = "catboost-fire",
) -> Optional[str]:
    """Log CatBoost model and metrics to MLflow; return run_id if logged."""
    if mlflow is None:
        print("MLflow not installed; skipping MLflow logging.")
        return None
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("coalguard-fire")
    with mlflow.start_run(run_name=run_name) as run:
        preds = (y_proba >= best_thr).astype(int)
        prec = precision_score(y_val, preds)
        rec = recall_score(y_val, preds)
        f1 = f1_score(y_val, preds)
        mlflow.log_params(
            {
                "iterations": model.get_param("iterations"),
                "depth": model.get_param("depth"),
                "learning_rate": model.get_param("learning_rate"),
                "l2_leaf_reg": model.get_param("l2_leaf_reg"),
                "random_strength": model.get_param("random_strength"),
            }
        )
        mlflow.log_metrics(
            {
                "val_precision": prec,
                "val_recall": rec,
                "val_f1": f1,
                "val_roc_auc": roc_auc_score(y_val, y_proba),
                "best_threshold": best_thr,
                "hit_at_2d": hit_at_2d,
            }
        )
        mlflow.catboost.log_model(model, artifact_path="cat_model")
        print(f"MLflow run logged: {run.info.run_id}, artifact=cat_model")
        return run.info.run_id


def load_catboost_from_mlflow(run_id: str, artifact_path: str = "cat_model") -> CatBoostClassifier:
    """Load CatBoost model from MLflow run."""
    if mlflow is None:
        raise RuntimeError("MLflow is not installed. Install mlflow to load models.")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.catboost.load_model(f"runs:/{run_id}/{artifact_path}")
    return model


def run_grid_search(
    estimator,
    param_grid: Dict,
    X_train,
    y_train,
    groups: Iterable,
    cv_splits: int = 3,
    scoring: str = "average_precision",
    fit_params: Optional[Dict] = None,
) -> GridSearchCV:
    cv = GroupKFold(n_splits=cv_splits)
    search = GridSearchCV(
        estimator,
        param_grid=param_grid,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        verbose=2,
    )
    if fit_params is None:
        fit_params = {}
    search.fit(X_train, y_train, groups=groups, **fit_params)
    print(f"Best params for {estimator.__class__.__name__}: {search.best_params_}")
    print(f"Best CV score ({scoring}): {search.best_score_:.3f}")
    return search


def maybe_apply_umap(X_train, X_val):
    if not USE_UMAP:
        return X_train, X_val
    if umap is None:
        print("UMAP not installed; skipping dimensionality reduction.")
        return X_train, X_val
    reducer = umap.UMAP(
        n_components=UMAP_COMPONENTS,
        n_neighbors=UMAP_NEIGHBORS,
        min_dist=UMAP_MIN_DIST,
        random_state=42,
        metric="euclidean",
    )
    X_train_r = reducer.fit_transform(X_train)
    X_val_r = reducer.transform(X_val)
    print(f"UMAP applied: {X_train.shape[1]} -> {X_train_r.shape[1]} dims")
    return X_train_r, X_val_r


def oversample_positives(X, y, factor: int = 1):
    if factor <= 1:
        return X, y, None
    pos_idx = y[y == 1].index
    if len(pos_idx) == 0:
        return X, y, None
    X_over = pd.concat([X, *(X.loc[pos_idx] for _ in range(factor - 1))], axis=0)
    y_over = pd.concat([y, *(y.loc[pos_idx] for _ in range(factor - 1))], axis=0)
    over_idx = pos_idx.repeat(factor - 1)
    return X_over, y_over, over_idx


def drop_correlated_features(X_train, X_val, threshold: float = 0.95):
    corr = X_train.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        high_corr = upper.index[upper[col] > threshold].tolist()
        to_drop.update(high_corr)
    if to_drop:
        print(f"Dropping {len(to_drop)} correlated features: {sorted(list(to_drop))[:10]}{'...' if len(to_drop)>10 else ''}")
    return X_train.drop(columns=to_drop, errors="ignore"), X_val.drop(columns=to_drop, errors="ignore"), to_drop


# ---------------------- LSTM ---------------------- #
class FireLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        logits = self.head(last)
        return logits.squeeze(-1)


def build_sequences(
    X,
    y,
    stack_ids,
    calendar,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    seq_len: int = 14,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create sliding window sequences per stack, aligned with train/val indices."""
    train_set = set(train_idx.tolist())
    val_set = set(val_idx.tolist())
    X_train_seq: List[np.ndarray] = []
    y_train_seq: List[int] = []
    X_val_seq: List[np.ndarray] = []
    y_val_seq: List[int] = []

    for stack_id, g in calendar.sort_values(["stack_id", "date"]).groupby("stack_id"):
        indices = g.index.tolist()
        if len(indices) < seq_len:
            continue
        for i in range(seq_len - 1, len(indices)):
            idx = indices[i]
            seq_indices = indices[i - seq_len + 1 : i + 1]
            seq_feat = X.loc[seq_indices].values
            target = y.loc[idx]
            if idx in train_set:
                X_train_seq.append(seq_feat)
                y_train_seq.append(target)
            elif idx in val_set:
                X_val_seq.append(seq_feat)
                y_val_seq.append(target)
    return (
        np.array(X_train_seq, dtype=np.float32),
        np.array(y_train_seq, dtype=np.float32),
        np.array(X_val_seq, dtype=np.float32),
        np.array(y_val_seq, dtype=np.float32),
    )


def train_lstm_model(
    X_train_seq: np.ndarray,
    y_train_seq: np.ndarray,
    X_val_seq: np.ndarray,
    y_val_seq: np.ndarray,
    lr: float = 1e-3,
    batch_size: int = 64,
    epochs: int = 10,
    pos_weight: float = 1.0,
    hidden_dim: int = 96,
    dropout: float = 0.2,
    gamma: float = 1.5,
    alpha: float = 0.5,
) -> Tuple[FireLSTM, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FireLSTM(input_dim=X_train_seq.shape[-1], hidden_dim=hidden_dim, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    pos_w_tensor = torch.tensor(pos_weight, device=device, dtype=torch.float32)

    def focal_bce(logits, targets):
        probs = torch.sigmoid(logits)
        targets = targets.float()
        ce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none", pos_weight=pos_w_tensor)
        p_t = probs * targets + (1 - probs) * (1 - targets)
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t) ** gamma * ce
        return loss.mean()

    def make_loader(X_arr, y_arr, shuffle):
        ds = TensorDataset(torch.from_numpy(X_arr), torch.from_numpy(y_arr))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(X_train_seq, y_train_seq, shuffle=True)
    val_loader = make_loader(X_val_seq, y_val_seq, shuffle=False)

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = focal_bce(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
        epoch_loss = total_loss / len(train_loader.dataset)

        model.eval()
        with torch.no_grad():
            val_logits = []
            val_targets = []
            for xb, yb in val_loader:
                xb = xb.to(device)
                logits = model(xb)
                val_logits.append(logits.cpu())
                val_targets.append(yb)
            if val_logits:
                val_logits = torch.cat(val_logits)
                val_targets = torch.cat(val_targets)
                val_loss = focal_bce(val_logits, val_targets).item()
                print(f"LSTM epoch {epoch+1}/{epochs}: train_loss={epoch_loss:.4f}, val_loss={val_loss:.4f}")

    # Collect validation probabilities
    model.eval()
    with torch.no_grad():
        val_logits = model(torch.from_numpy(X_val_seq).to(device))
        val_proba = torch.sigmoid(val_logits).cpu().numpy()
    return model, val_proba


def main() -> None:
    calendar = build_full_calendar()
    calendar.to_csv("Data/CalendarDataset.csv")
    X, y, stack_ids = prepare_features(calendar)

    print_top_correlations(X, y, top_n=15)

    train_idx, val_idx = per_stack_time_split(calendar, train_fraction=0.8)
    X_train, X_val = X.loc[train_idx], X.loc[val_idx]
    y_train, y_val = y.loc[train_idx], y.loc[val_idx]
    groups = stack_ids.loc[train_idx]

    # Oversample positives in train
    X_train, y_train, over_idx = oversample_positives(X_train, y_train, factor=POS_OVERSAMPLE)
    if over_idx is not None:
        groups = pd.concat([groups, groups.loc[over_idx]])

    # Feature selection: drop highly correlated features based on train only
    X_train, X_val, dropped_feats = drop_correlated_features(X_train, X_val, threshold=CORR_THRESHOLD)

    # Optional UMAP reduction (helps tree models on wide feature sets)
    X_train_red, X_val_red = maybe_apply_umap(X_train, X_val)

    sample_weights, pos_weight = compute_sample_weights(y_train.values, penalty=FN_PENALTY)
    print(f"Train positives: {int(y_train.sum())}, Val positives: {int(y_val.sum())}, pos_weight={pos_weight:.1f}")

    # ---------------------- LSTM ---------------------- #
    seq_len = 14
    X_train_seq, y_train_seq, X_val_seq, y_val_seq = build_sequences(
        X, y, stack_ids, calendar, train_idx, val_idx, seq_len=seq_len
    )
    if len(X_train_seq) > 0 and len(X_val_seq) > 0:
        print(f"LSTM sequences: train={len(X_train_seq)}, val={len(X_val_seq)}, seq_len={seq_len}")
        try:
            seq_counts = np.bincount(y_train_seq.astype(int))
            seq_pos_weight = (seq_counts[0] / max(1, seq_counts[1])) * FN_PENALTY
            lstm_model, lstm_val_proba = train_lstm_model(
                X_train_seq,
                y_train_seq,
                X_val_seq,
                y_val_seq,
                pos_weight=seq_pos_weight,
                hidden_dim=96,
                dropout=0.2,
                epochs=10,
            )
            report_model("LSTM", y_val_seq, lstm_val_proba, beta=BETA_THRESHOLD)
        except Exception as e:
            print(f"LSTM training failed: {e}")
    else:
        print("Not enough data to build LSTM sequences.")

    # CatBoost baseline (handles categorical encodings already in features)
    cat_model = CatBoostClassifier(
        iterations=600,
        learning_rate=0.05,
        depth=5,
        loss_function="Logloss",
        eval_metric="PRAUC",
        l2_leaf_reg=5.0,
        random_strength=1.0,
        verbose=50,
        class_weights=[1.0, pos_weight],
    )
    cat_model.fit(X_train, y_train, sample_weight=sample_weights, eval_set=(X_val, y_val))
    cat_val_proba = cat_model.predict_proba(X_val)[:, 1]
    cat_best_thr = report_model("CatBoost", y_val, cat_val_proba, beta=BETA_THRESHOLD)
    threshold_table(y_val, cat_val_proba, calendar.loc[val_idx, "days_to_fire"], window=2, betas=(1, 2))
    cat_hit_thr, cat_hit = best_hit_threshold(
        y_val, cat_val_proba, calendar.loc[val_idx, "days_to_fire"], target_hit=0.7, window=2
    )
    print(f"CatBoost threshold for hit@+2d >=0.7: thr={cat_hit_thr:.3f}, achieved hit={cat_hit:.3f}")
    log_catboost_to_mlflow(
        model=cat_model,
        X_val=X_val,
        y_val=y_val,
        y_proba=cat_val_proba,
        best_thr=cat_best_thr,
        hit_at_2d=cat_hit,
    )

    # RandomForest with grid search
    rf_params = {
        "n_estimators": [200, 400],
        "max_depth": [4, 8],
        "min_samples_leaf": [1, 3],
        "max_features": ["sqrt", "log2"],
    }
    rf_base = RandomForestClassifier(
        random_state=42,
        class_weight={0: 1.0, 1: pos_weight},
        n_jobs=-1,
    )
    rf_search = run_grid_search(
        rf_base,
        rf_params,
        X_train_red,
        y_train,
        groups=groups,
        fit_params={"sample_weight": sample_weights},
    )
    rf_val_proba = rf_search.best_estimator_.predict_proba(X_val_red)[:, 1]
    report_model("RandomForest (grid)", y_val, rf_val_proba, beta=BETA_THRESHOLD)

    # XGBoost with grid search
    xgb_params = {
        "n_estimators": [300, 500],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "scale_pos_weight": [max(1.0, pos_weight * f) for f in (0.5, 1.0, 1.5)],
    }
    xgb_base = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        scale_pos_weight=pos_weight,
        n_jobs=-1,
    )
    xgb_search = run_grid_search(
        xgb_base,
        xgb_params,
        X_train_red,
        y_train,
        groups=groups,
        fit_params={"sample_weight": sample_weights},
    )
    xgb_val_proba = xgb_search.best_estimator_.predict_proba(X_val_red)[:, 1]
    report_model("XGBoost (grid)", y_val, xgb_val_proba, beta=BETA_THRESHOLD)

    # Optional LightGBM (if installed) with halving search to cut time
    try:
        import lightgbm as lgb
    except ImportError:
        lgb = None
    if lgb is not None:
        lgb_params = {
            "learning_rate": [0.05, 0.1],
            "max_depth": [-1, 8],
            "num_leaves": [31, 63],
            "subsample": [0.8, 1.0],
            "colsample_bytree": [0.8, 1.0],
            "min_child_samples": [10, 30],
            "scale_pos_weight": [max(1.0, pos_weight * f) for f in (0.8, 1.0, 1.2)],
        }
        lgb_base = lgb.LGBMClassifier(
            objective="binary",
            metric="binary_logloss",
            random_state=42,
            n_jobs=-1,
            n_estimators=300,
        )
        lgb_search = HalvingRandomSearchCV(
            estimator=lgb_base,
            param_distributions=lgb_params,
            factor=2,
            resource="n_estimators",
            max_resources=400,
            min_resources=100,
            scoring="average_precision",
            cv=GroupKFold(n_splits=2),
            random_state=42,
            n_jobs=-1,
            verbose=2,
        )
        lgb_search.fit(X_train_red, y_train, groups=groups, sample_weight=sample_weights)
        print(f"Best params for LightGBM (halving): {lgb_search.best_params_}")
        print(f"Best CV score (AP): {lgb_search.best_score_:.3f}")
        lgb_val_proba = lgb_search.best_estimator_.predict_proba(X_val_red)[:, 1]
        report_model("LightGBM (halving)", y_val, lgb_val_proba, beta=BETA_THRESHOLD)
    else:
        print("LightGBM not installed; skipping.")


if __name__ == "__main__":
    main()
