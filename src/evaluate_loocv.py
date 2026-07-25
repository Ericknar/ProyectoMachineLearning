"""
evaluate_loocv.py
------------------
Validación cruzada LEAVE-ONE-OUT (LOOCV).

En vez de un solo split fijo de train/val/test, se entrena el modelo
UNA VEZ POR CADA secuencia disponible, dejándola como "examen" y usando
TODAS las demás para entrenar. Al final se promedia el error de todas
las rondas — mucho más confiable que un solo split con 2-3 sesiones fijas.

>>> AJUSTA LOS HIPERPARÁMETROS EN EL DICCIONARIO CONFIG DE AQUÍ ABAJO <<<

Genera en out/loocv_<timestamp>/:
  - resultados_por_ronda.csv   (una fila por sesión dejada fuera, con su error)
  - resumen.json               (MAE promedio de la LSTM vs. el baseline)
  - errores_por_ronda.png      (gráfico comparando el error ronda a ronda)
"""

import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from dataset import load_processed_dataset, make_sequences, RunningPaceDataset
from models import LSTMPaceModel

# =========================================================================
#  CONFIG — AJUSTA AQUÍ TUS HIPERPARÁMETROS Y VUELVE A CORRER EL ARCHIVO
# =========================================================================
CONFIG = {
    "window": 4,
    "hidden": 8,
    "layers": 1,
    "epochs": 100,
    "lr": 0.01,
    "batch_size": 4,
    "seed": 42,
    "run_name": None,   # ej. "loocv_intento1" -> si es None, se usa timestamp
    "target_mode": "relative",  # "absolute" (ritmo directo) o "relative" (residual vs. el baseline)
}
# =========================================================================

OUT_DIR = Path(__file__).resolve().parent.parent / "out"


def mae(pred: np.ndarray, real: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - real)))


def make_run_dir(cfg: dict) -> Path:
    if cfg["run_name"]:
        name = cfg["run_name"]
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        name = f"loocv_{timestamp}_w{cfg['window']}_h{cfg['hidden']}_L{cfg['layers']}_e{cfg['epochs']}"
    run_dir = OUT_DIR / name
    run_dir.mkdir(parents=True, exist_ok=bool(cfg["run_name"]))
    return run_dir


def train_one_round(X_train, y_train, cfg, n_features):
    """Entrena un modelo NUEVO (desde cero) con los datos de esta ronda."""
    torch.manual_seed(cfg["seed"])
    train_ds = RunningPaceDataset(X_train, y_train)
    loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)

    model = LSTMPaceModel(n_features=n_features, hidden_size=cfg["hidden"], num_layers=cfg["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.MSELoss()

    model.train()
    for _ in range(cfg["epochs"]):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()
    return model


def run(cfg: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(cfg)
    print(f"Guardando resultados de esta corrida LOOCV en: {run_dir}\n")

    df = load_processed_dataset()
    X, y, baseline = make_sequences(df, cfg["window"], target_mode=cfg["target_mode"])
    n_sequences, _, n_features = X.shape

    print(f"Total de secuencias disponibles: {n_sequences} (una ronda por cada una)")
    print(f"Modo de predicción: {cfg['target_mode']}\n")

    rows = []
    for i in range(n_sequences):
        # ---- separar la ronda i como "examen", el resto para entrenar ----
        X_test_raw = X[i:i + 1]
        y_test = y[i:i + 1]
        baseline_test = float(baseline[i])
        X_train_raw = np.delete(X, i, axis=0)
        y_train = np.delete(y, i, axis=0)

        # ---- normalizar SOLO con los datos de entrenamiento de esta ronda ----
        scaler = StandardScaler()
        scaler.fit(X_train_raw.reshape(-1, n_features))

        def scale(arr):
            shape = arr.shape
            return scaler.transform(arr.reshape(-1, n_features)).reshape(shape).astype(np.float32)

        X_train = scale(X_train_raw)
        X_test = scale(X_test_raw)

        # ---- entrenar un modelo nuevo para esta ronda ----
        model = train_one_round(X_train, y_train, cfg, n_features)

        # ---- predecir la sesión dejada fuera ----
        model.eval()
        with torch.no_grad():
            pred_raw_output = model(torch.tensor(X_test, dtype=torch.float32)).item()

        # ---- reconstruir la predicción ABSOLUTA (para poder comparar en las mismas unidades siempre) ----
        if cfg["target_mode"] == "relative":
            pred_lstm = pred_raw_output + baseline_test   # residual predicho + baseline = ritmo absoluto
            real = baseline_test + float(y_test[0])        # baseline + residual real = ritmo absoluto real
        else:
            pred_lstm = pred_raw_output
            real = float(y_test[0])

        pred_baseline = baseline_test

        rows.append({
            "ronda": i,
            "fecha_sesion_dejada_fuera": str(df["fecha"].iloc[i + cfg["window"]].date()),
            "ritmo_real_seg_km": real,
            "ritmo_predicho_lstm_seg_km": pred_lstm,
            "ritmo_predicho_baseline_seg_km": pred_baseline,
            "error_abs_lstm": abs(pred_lstm - real),
            "error_abs_baseline": abs(pred_baseline - real),
        })
        print(f"ronda {i+1:2d}/{n_sequences} | real={real:7.1f} | LSTM={pred_lstm:7.1f} "
              f"(err={abs(pred_lstm-real):5.1f}) | baseline={pred_baseline:7.1f} (err={abs(pred_baseline-real):5.1f})")

    # ---- agregar resultados ----
    import csv
    with open(run_dir / "resultados_por_ronda.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    mae_lstm = mae(np.array([r["ritmo_predicho_lstm_seg_km"] for r in rows]),
                    np.array([r["ritmo_real_seg_km"] for r in rows]))
    mae_baseline = mae(np.array([r["ritmo_predicho_baseline_seg_km"] for r in rows]),
                        np.array([r["ritmo_real_seg_km"] for r in rows]))

    real_all = np.array([r["ritmo_real_seg_km"] for r in rows])
    pred_lstm_all = np.array([r["ritmo_predicho_lstm_seg_km"] for r in rows])
    pred_baseline_all = np.array([r["ritmo_predicho_baseline_seg_km"] for r in rows])
    r2_lstm = float(r2_score(real_all, pred_lstm_all))
    r2_baseline = float(r2_score(real_all, pred_baseline_all))

    summary = {
        **cfg,
        "n_rondas": n_sequences,
        "mae_lstm_seg_km": mae_lstm,
        "mae_baseline_seg_km": mae_baseline,
        "mejora_vs_baseline_pct": 100 * (mae_baseline - mae_lstm) / mae_baseline if mae_baseline else None,
        "r2_lstm": r2_lstm,
        "r2_baseline": r2_baseline,
    }
    with open(run_dir / "resumen.json", "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # ---- gráfico: error por ronda, LSTM vs baseline ----
    plt.figure(figsize=(9, 4.5))
    idx = np.arange(n_sequences)
    width = 0.35
    plt.bar(idx - width / 2, [r["error_abs_lstm"] for r in rows], width, label="LSTM")
    plt.bar(idx + width / 2, [r["error_abs_baseline"] for r in rows], width, label="Baseline (promedio móvil)")
    plt.axhline(mae_lstm, color="C0", linestyle="--", linewidth=1, label=f"MAE LSTM promedio ({mae_lstm:.1f})")
    plt.axhline(mae_baseline, color="C1", linestyle="--", linewidth=1, label=f"MAE baseline promedio ({mae_baseline:.1f})")
    plt.xlabel("Ronda (sesión dejada fuera)")
    plt.ylabel("Error absoluto (seg/km)")
    plt.title("Leave-one-out — error por ronda")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(run_dir / "errores_por_ronda.png", dpi=150)
    plt.close()

    print("\n" + "=" * 50)
    print(f"MAE promedio LSTM:     {mae_lstm:.2f} seg/km")
    print(f"MAE promedio baseline: {mae_baseline:.2f} seg/km")
    print(f"Mejora vs. baseline:   {summary['mejora_vs_baseline_pct']:.1f}%")
    print(f"R² LSTM:               {r2_lstm:.3f}")
    print(f"R² baseline:           {r2_baseline:.3f}")
    print("=" * 50)
    print("\nResultados guardados en:", run_dir)


if __name__ == "__main__":
    run(CONFIG)