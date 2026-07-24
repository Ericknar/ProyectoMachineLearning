"""
train.py
--------
Entrena la LSTMPaceModel (single-output, predice ritmo) y guarda en out/:
  - modelo entrenado (modelo_lstm_ritmo.pt)
  - curva de pérdida (loss_curve.png)
  - predicho vs. real en test (pred_vs_real.png)
  - métricas (metrics.json), incluyendo comparación contra el baseline

Uso:
    python src/train.py
    python src/train.py --window 6 --hidden 32 --epochs 300 --lr 0.01
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import FEATURE_COLUMNS, build_train_val_test
from models import LSTMPaceModel, MovingAverageBaseline

OUT_DIR = Path(__file__).resolve().parent.parent / "out"


def mae(pred: np.ndarray, real: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - real)))


def run(args):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    train_ds, val_ds, test_ds, scaler = build_train_val_test(
        window_size=args.window, val_sessions=args.val_sessions, test_sessions=args.test_sessions
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    n_features = len(FEATURE_COLUMNS)
    model = LSTMPaceModel(n_features=n_features, hidden_size=args.hidden, num_layers=args.layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    train_losses, val_losses = [], []

    for epoch in range(1, args.epochs + 1):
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
                X_val, y_val = val_ds.X, val_ds.y
                val_loss = criterion(model(X_val), y_val).item()
            val_losses.append(val_loss)

        if epoch % max(1, args.epochs // 10) == 0 or epoch == 1:
            msg = f"epoch {epoch:4d} | train_loss={epoch_loss:.2f}"
            if val_losses:
                msg += f" | val_loss={val_losses[-1]:.2f}"
            print(msg)

    # ---- Guardar modelo ----
    torch.save(model.state_dict(), OUT_DIR / "modelo_lstm_ritmo.pt")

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
    plt.savefig(OUT_DIR / "loss_curve.png", dpi=150)
    plt.close()

    # ---- Evaluación en test ----
    results = {"window_size": args.window, "hidden_size": args.hidden, "epochs": args.epochs}
    if test_ds is not None and len(test_ds) > 0:
        model.eval()
        with torch.no_grad():
            pred_test = model(test_ds.X).numpy().flatten()
        real_test = test_ds.y.numpy().flatten()

        baseline = MovingAverageBaseline(target_feature_index=FEATURE_COLUMNS.index("ritmo_medio_seg"))
        pred_baseline = baseline.predict(test_ds.X).numpy().flatten()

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
        lims = [min(pred_test.min(), real_test.min()) - 5, max(pred_test.max(), real_test.max()) + 5]
        plt.plot(lims, lims, "--", color="gray", label="Predicción perfecta")
        plt.scatter(real_test, pred_test, label="LSTM", zorder=3)
        plt.scatter(real_test, pred_baseline, label="Baseline (promedio móvil)", marker="x", zorder=2)
        plt.xlabel("Ritmo real (seg/km)")
        plt.ylabel("Ritmo predicho (seg/km)")
        plt.title("Predicho vs. real — conjunto de test")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT_DIR / "pred_vs_real.png", dpi=150)
        plt.close()
    else:
        print("Aviso: no hay suficientes sesiones para un conjunto de test; solo se entrenó el modelo.")

    with open(OUT_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\nResultados guardados en:", OUT_DIR)
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Entrena la LSTM single-output de predicción de ritmo.")
    parser.add_argument("--window", type=int, default=4, help="N.º de sesiones pasadas usadas como entrada")
    parser.add_argument("--hidden", type=int, default=16, help="Tamaño del estado oculto de la LSTM")
    parser.add_argument("--layers", type=int, default=1, help="N.º de capas LSTM")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--val_sessions", type=int, default=3, help="N.º de secuencias finales para validación")
    parser.add_argument("--test_sessions", type=int, default=3, help="N.º de secuencias finales para test")
    parser.add_argument("--seed", type=int, default=42)
    run(parser.parse_args())
