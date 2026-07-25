"""
dataset.py
----------
Construye las secuencias de entrada/salida para la LSTM a partir del
dataset de sesiones (data/processed/dataset_sesiones_features.csv).

Enfoque: SINGLE-OUTPUT — el modelo predice únicamente el ritmo medio
(en segundos por km) de la siguiente sesión, a partir de una ventana
de sesiones anteriores.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# Variables de entrada (features) usadas en cada paso de la secuencia.
# NOTA: se probó reducir a un set de 10 variables no redundantes (según la
# matriz de correlación), pero empíricamente dio PEOR resultado (MAE 37.35 y
# R² -0.455, vs. MAE 34.02 y R² -0.153 con las 14 originales). Con un dataset
# tan chico, la "redundancia" entre variables no necesariamente perjudica al
# modelo -- puede reforzar la misma señal en vez de ser solo ruido. Por eso
# se mantienen las 14 variables originales como versión oficial.
FEATURE_COLUMNS = [
    "ritmo_medio_seg",
    "fc_media",
    "fc_max",
    "distancia_km",
    "ascenso_m",
    "cadencia_media",
    "zancada_m",
    "ritmo_std_vueltas",
    "split_diff_seg",
    "dias_descanso",
    "ritmo_por_fc",
    "carga_7d",
    "ratio_carga_aguda_cronica",
    "tendencia_ritmo",
]

TARGET_COLUMN = "ritmo_medio_seg"  # lo único que predice el modelo (single-output)


def load_processed_dataset() -> pd.DataFrame:
    path = PROCESSED_DIR / "dataset_sesiones_features.csv"
    df = pd.read_csv(path, parse_dates=["fecha"])
    df = df.sort_values("fecha").reset_index(drop=True)
    # Las primeras filas tienen NaN en columnas rolling/derivadas; se rellenan
    # con el primer valor válido hacia atrás y hacia adelante como fallback simple.
    df[FEATURE_COLUMNS] = df[FEATURE_COLUMNS].bfill().ffill()
    return df


def make_sequences(df: pd.DataFrame, window_size: int, target_mode: str = "absolute"):
    """
    Genera ejemplos (X, y, baseline) con ventana deslizante:
      X        = features de las 'window_size' sesiones anteriores
      baseline = promedio del ritmo (seg/km) de esas mismas sesiones
                 (esto ES la predicción del baseline de promedio móvil)
      y        depende de target_mode:
        - "absolute": y = ritmo medio (seg/km) real de la sesión siguiente
        - "relative": y = ritmo real - baseline
                      (el "residual" que el modelo debe aprender a corregir
                      sobre la predicción ingenua del promedio móvil)
    """
    if target_mode not in ("absolute", "relative"):
        raise ValueError("target_mode debe ser 'absolute' o 'relative'")

    features = df[FEATURE_COLUMNS].values.astype(np.float32)
    target_raw = df[TARGET_COLUMN].values.astype(np.float32)
    target_idx_in_features = FEATURE_COLUMNS.index(TARGET_COLUMN)

    X, y, baseline = [], [], []
    for i in range(len(df) - window_size):
        window = features[i: i + window_size]
        base = float(window[:, target_idx_in_features].mean())
        real_next = target_raw[i + window_size]

        X.append(window)
        baseline.append(base)
        y.append(real_next - base if target_mode == "relative" else real_next)

    return np.array(X), np.array(y), np.array(baseline)


class RunningPaceDataset(Dataset):
    """Dataset de PyTorch sobre secuencias ya generadas y normalizadas."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_train_val_test(window_size: int = 4, val_sessions: int = 3, test_sessions: int = 3,
                          target_mode: str = "absolute"):
    """
    Divide por SESIONES COMPLETAS (no por secuencias mezcladas al azar),
    para no filtrar información del futuro hacia el pasado.
    Devuelve datasets ya normalizados, el scaler ajustado solo con train,
    y el array de baseline (promedio móvil) por ejemplo, para poder
    reconstruir la predicción absoluta si target_mode="relative".
    """
    df = load_processed_dataset()
    X, y, baseline = make_sequences(df, window_size, target_mode=target_mode)

    n = len(X)
    n_test = test_sessions
    n_val = val_sessions
    n_train = n - n_val - n_test
    if n_train < 5:
        raise ValueError(
            f"Muy pocas secuencias para entrenar ({n_train}). "
            "Reduce window_size, val_sessions o test_sessions, o agrega más sesiones a data/raw."
        )

    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:n_train + n_val], y[n_train:n_train + n_val]
    X_test, y_test = X[n_train + n_val:], y[n_train + n_val:]
    baseline_test = baseline[n_train + n_val:]

    # Normalización: se ajusta (fit) SOLO con train, para no filtrar info de val/test
    n_features = X_train.shape[-1]
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, n_features))

    def scale(X):
        shape = X.shape
        return scaler.transform(X.reshape(-1, n_features)).reshape(shape).astype(np.float32)

    train_ds = RunningPaceDataset(scale(X_train), y_train)
    val_ds = RunningPaceDataset(scale(X_val), y_val) if n_val > 0 else None
    test_ds = RunningPaceDataset(scale(X_test), y_test) if n_test > 0 else None

    return train_ds, val_ds, test_ds, scaler, baseline_test