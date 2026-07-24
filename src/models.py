"""
models.py
---------
Red neuronal principal del proyecto: una LSTM single-output que predice
el ritmo medio (seg/km) de la siguiente sesión de entrenamiento.
"""

import torch
import torch.nn as nn


class LSTMPaceModel(nn.Module):
    """
    Input:  secuencia de sesiones pasadas -> (batch, window_size, n_features)
    Output: un solo número por ejemplo -> ritmo estimado de la siguiente sesión (batch, 1)
    """

    def __init__(self, n_features: int, hidden_size: int = 16, num_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2 if hidden_size > 1 else hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size // 2 if hidden_size > 1 else hidden_size, 1),
        )

    def forward(self, x):
        # x: (batch, window_size, n_features)
        _, (h_n, _) = self.lstm(x)   # h_n: (num_layers, batch, hidden_size)
        last_hidden = h_n[-1]         # memoria final de la secuencia: (batch, hidden_size)
        return self.head(last_hidden)  # (batch, 1)


class MovingAverageBaseline:
    """
    Baseline NO neuronal para comparar: predice el ritmo de la siguiente
    sesión como el promedio del ritmo de las sesiones de la ventana de entrada.
    Sirve para demostrar qué tanto aporta la LSTM frente a algo trivial.
    """

    def __init__(self, target_feature_index: int = 0):
        self.idx = target_feature_index

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        # X: (batch, window_size, n_features) YA NORMALIZADO -> el baseline
        # se calcula igual, solo como referencia relativa dentro del mismo espacio.
        return X[:, :, self.idx].mean(dim=1, keepdim=True)
