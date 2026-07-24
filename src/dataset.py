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
# Se dejó fuera lo redundante detectado en la matriz de correlación
# (calorías, n_vueltas, descenso, duración en segundos, ritmo en min/km).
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


def make_sequences(df: pd.DataFrame, window_size: int):
    """
    Genera ejemplos (X, y) con ventana deslizante:
      X = features de las 'window_size' sesiones anteriores
      y = ritmo medio (seg/km) de la sesión siguiente
    """
    features = df[FEATURE_COLUMNS].values.astype(np.float32)
    target = df[TARGET_COLUMN].values.astype(np.float32)

    X, y = [], []
    for i in range(len(df) - window_size):
        X.append(features[i: i + window_size])
        y.append(target[i + window_size])
    return np.array(X), np.array(y)


class RunningPaceDataset(Dataset):
    """Dataset de PyTorch sobre secuencias ya generadas y normalizadas."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def build_train_val_test(window_size: int = 4, val_sessions: int = 3, test_sessions: int = 3):
    """
    Divide por SESIONES COMPLETAS (no por secuencias mezcladas al azar),
    para no filtrar información del futuro hacia el pasado.
    Devuelve datasets ya normalizados y el scaler ajustado solo con train.
    """
    df = load_processed_dataset()
    X, y = make_sequences(df, window_size)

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

    return train_ds, val_ds, test_ds, scaler
