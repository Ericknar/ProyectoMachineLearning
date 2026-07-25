"""
train.py
--------
Entrena la LSTMPaceModel (single-output, predice ritmo).

>>> PARA AJUSTAR HIPERPARÁMETROS: edita el diccionario CONFIG de aquí abajo <<<
No hace falta usar la terminal con argumentos — solo cambia los valores y
corre el archivo (botón ▶ de VSC, o clic derecho > "Run Python File").

Cada corrida crea su PROPIA carpeta dentro de out/ (no se sobrescribe nada):

  out/
  ├── runs_summary.csv                        <- resumen de TODAS las corridas
  └── 2026-07-24_193000_w4_h16_L1_e200/        <- carpeta de esta corrida
      ├── modelo_lstm_ritmo.pt
      ├── loss_curve.png
      ├── pred_vs_real.png
      └── metrics.json
"""

import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FEATURE_COLUMNS, build_train_val_test
from models import LSTMPaceModel

# =========================================================================
#  CONFIG — AJUSTA AQUÍ TUS HIPERPARÁMETROS Y VUELVE A CORRER EL ARCHIVO
# =========================================================================
CONFIG = {
    "window": 4,          # cuántas sesiones pasadas ve el modelo para predecir la siguiente
    "hidden": 16,          # tamaño de la memoria interna de la LSTM (más = más capacidad, más riesgo de sobreajuste)
    "layers": 1,           # número de capas LSTM apiladas
    "epochs": 200,         # cuántas veces recorre todo el set de entrenamiento
    "lr": 0.01,            # qué tan grandes son los ajustes en cada paso de entrenamiento
    "batch_size": 4,       # cuántos ejemplos ve el modelo antes de ajustar sus pesos
    "val_sessions": 3,     # cuántas secuencias finales se apartan para validación
    "test_sessions": 3,    # cuántas secuencias finales se apartan para test
    "seed": 42,            # semilla aleatoria (mismo valor = resultados reproducibles)
    "run_name": None,      # ej. "intento_2_menos_overfitting" -> si es None, se usa timestamp + hiperparámetros
}
# =========================================================================

OUT_DIR = Path(__file__).resolve().parent.parent / "out"


def mae(pred: np.ndarray, real: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - real)))


def make_run_dir(cfg: dict) -> Path:
    """Crea (y devuelve) la carpeta única de esta corrida dentro de out/."""
    if cfg["run_name"]:
        name = cfg["run_name"]
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        name = f"{timestamp}_w{cfg['window']}_h{cfg['hidden']}_L{cfg['layers']}_e{cfg['epochs']}"
    run_dir = OUT_DIR / name
    run_dir.mkdir(parents=True, exist_ok=bool(cfg["run_name"]))
    return run_dir


def append_to_summary(run_dir: Path, results: dict):
    """Agrega una fila al out/runs_summary.csv con los resultados de esta corrida."""
    summary_path = OUT_DIR / "runs_summary.csv"
    row = {"run": run_dir.name, **results}
    file_exists = summary_path.exists()
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def raw_moving_average_baseline(X_scaled: np.ndarray, scaler, target_idx: int) -> np.ndarray:
    """
    Baseline NO neuronal: promedio del ritmo (en seg/km REALES, no normalizados)
    de las sesiones de la ventana de entrada. Se revierte la normalización
    (usando la media/desviación del scaler) antes de promediar, para poder
    comparar en las mismas unidades que el ritmo real.
    """
    col_scaled = X_scaled[:, :, target_idx]                      # (batch, window)
    col_raw = col_scaled * scaler.scale_[target_idx] + scaler.mean_[target_idx]
    return col_raw.mean(axis=1)                                   # (batch,)


def run(cfg: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = make_run_dir(cfg)
    print(f"Guardando resultados de esta corrida en: {run_dir}\n")
    torch.manual_seed(cfg["seed"])

    train_ds, val_ds, test_ds, scaler, _ = build_train_val_test(
        window_size=cfg["window"], val_sessions=cfg["val_sessions"], test_sessions=cfg["test_sessions"]
    )
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True)

    n_features = len(FEATURE_COLUMNS)
    model = LSTMPaceModel(n_features=n_features, hidden_size=cfg["hidden"], num_layers=cfg["layers"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        epoch_loss = 0.0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(X_batch)
        epoch_loss /= len(train_ds)
        train_losses.append(epoch_loss)

        if val_ds is not None and len(val_ds) > 0:
            model.eval()
            with torch.no_grad():
                val_loss = criterion(model(val_ds.X), val_ds.y).item()
            val_losses.append(val_loss)

        if epoch % max(1, cfg["epochs"] // 10) == 0 or epoch == 1:
            msg = f"epoch {epoch:4d} | train_loss={epoch_loss:.2f}"
            if val_losses:
                msg += f" | val_loss={val_losses[-1]:.2f}"
            print(msg)

    # ---- Guardar modelo ----
    torch.save(model.state_dict(), run_dir / "modelo_lstm_ritmo.pt")

    # ---- Curva de pérdida ----
    plt.figure(figsize=(7, 4))
    plt.plot(train_losses, label="Train loss")
    if val_losses:
        plt.plot(val_losses, label="Val loss")
    plt.xlabel("Época")
    plt.ylabel("MSE (seg/km²)")
    plt.title("Curva de pérdida — LSTM ritmo (single-output)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(run_dir / "loss_curve.png", dpi=150)
    plt.close()

    # ---- Evaluación en test ----
    results = {"window_size": cfg["window"], "hidden_size": cfg["hidden"], "epochs": cfg["epochs"]}
    if test_ds is not None and len(test_ds) > 0:
        model.eval()
        with torch.no_grad():
            pred_test = model(test_ds.X).numpy().flatten()
        real_test = test_ds.y.numpy().flatten()

        target_idx = FEATURE_COLUMNS.index("ritmo_medio_seg")
        pred_baseline = raw_moving_average_baseline(test_ds.X.numpy(), scaler, target_idx)

        mae_lstm = mae(pred_test, real_test)
        mae_baseline = mae(pred_baseline, real_test)

        results.update({
            "mae_lstm_seg_km": mae_lstm,
            "mae_baseline_promedio_movil_seg_km": mae_baseline,
            "mejora_vs_baseline_pct": 100 * (mae_baseline - mae_lstm) / mae_baseline if mae_baseline else None,
            "n_test_examples": len(real_test),
        })

        # ---- Predicho vs. real ----
        plt.figure(figsize=(5.5, 5.5))
        all_vals = np.concatenate([pred_test, real_test, pred_baseline])
        lims = [all_vals.min() - 5, all_vals.max() + 5]
        plt.plot(lims, lims, "--", color="gray", label="Predicción perfecta")
        plt.scatter(real_test, pred_test, label="LSTM", zorder=3)
        plt.scatter(real_test, pred_baseline, label="Baseline (promedio móvil)", marker="x", zorder=2)
        plt.xlabel("Ritmo real (seg/km)")
        plt.ylabel("Ritmo predicho (seg/km)")
        plt.title("Predicho vs. real — conjunto de test")
        plt.legend()
        plt.tight_layout()
        plt.savefig(run_dir / "pred_vs_real.png", dpi=150)
        plt.close()
    else:
        print("Aviso: no hay suficientes sesiones para un conjunto de test; solo se entrenó el modelo.")

    with open(run_dir / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    append_to_summary(run_dir, results)

    print("\nResultados guardados en:", run_dir)
    print("Resumen acumulado actualizado en:", OUT_DIR / "runs_summary.csv")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run(CONFIG)