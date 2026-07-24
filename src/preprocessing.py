"""
preprocessing.py
-----------------
Lee los CSV crudos de data/raw/ (exportaciones de reloj deportivo, una fila
por vuelta + una fila "Resumen"), y construye un dataset con una fila por
sesión de entrenamiento, incluyendo variables originales y derivadas.

Uso:
    python src/preprocessing.py
Genera:
    data/processed/dataset_sesiones_features.csv
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

MONTHS = {
    "ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6,
    "jul": 7, "ago": 8, "sep": 9, "oct": 10, "nov": 11, "dic": 12,
}
YEAR = 2026  # año asumido de las sesiones; ajustar si se agregan datos de otro año


def parse_time_to_sec(value) -> float:
    """Convierte 'mm:ss' o 'h:mm:ss' a segundos. Devuelve NaN si falta el dato."""
    if isinstance(value, (int, float)):
        return float(value) if not pd.isna(value) else np.nan
    s = str(value).strip().strip('"')
    if s in ("--", ""):
        return np.nan
    parts = [float(p) for p in s.split(":")]
    if len(parts) == 3:
        h, m, sec = parts
    elif len(parts) == 2:
        h, (m, sec) = 0, parts
    else:
        return np.nan
    return h * 3600 + m * 60 + sec


def parse_val(value) -> float:
    """Convierte un valor numérico con posibles comas/comillas a float."""
    if isinstance(value, (int, float)):
        return float(value) if not pd.isna(value) else np.nan
    s = str(value).strip().strip('"').replace(",", "")
    if s in ("--", ""):
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def parse_filename_date(path: Path) -> pd.Timestamp:
    """Extrae la fecha de nombres tipo '13feb_2.csv' -> 2026-02-13."""
    match = re.match(r"(\d+)([a-z]+)_(\d+)", path.stem)
    day, month_abbr, _ = match.groups()
    return pd.Timestamp(year=YEAR, month=MONTHS[month_abbr], day=int(day))


def build_session_row(path: Path) -> dict:
    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    summary = df[df["Vueltas"] == "Resumen"].iloc[0]
    laps = df[df["Vueltas"] != "Resumen"].copy()

    laps["ritmo_seg"] = laps["Ritmo medio min/km"].apply(parse_time_to_sec)
    laps["fc_media"] = laps["Frecuencia cardiaca media ppm"].apply(parse_val)
    laps["cadencia"] = laps["Cadencia de carrera media ppm"].apply(parse_val)

    n_laps = len(laps)
    half = max(1, n_laps // 2)
    split_diff = laps["ritmo_seg"].iloc[half:].mean() - laps["ritmo_seg"].iloc[:half].mean()
    cadencia_drop = laps["cadencia"].iloc[:half].mean() - laps["cadencia"].iloc[half:].mean()

    return {
        "archivo": path.name,
        "fecha": parse_filename_date(path),
        "ritmo_medio_seg": parse_time_to_sec(summary["Ritmo medio min/km"]),
        "fc_media": parse_val(summary["Frecuencia cardiaca media ppm"]),
        "fc_max": parse_val(summary["FC máxima ppm"]),
        "distancia_km": parse_val(summary["Distancia km"]),
        "duracion_seg": parse_time_to_sec(summary["Tiempo"]),
        "ascenso_m": parse_val(summary["Ascenso total m"]),
        "descenso_m": parse_val(summary["Descenso total m"]),
        "cadencia_media": parse_val(summary["Cadencia de carrera media ppm"]),
        "zancada_m": parse_val(summary["Longitud media de zancada m"]),
        "calorias": parse_val(summary["Calorías C"]),
        "n_vueltas": n_laps,
        "ritmo_std_vueltas": laps["ritmo_seg"].std(),
        "fc_std_vueltas": laps["fc_media"].std(),
        "cadencia_std_vueltas": laps["cadencia"].std(),
        "split_diff_seg": split_diff,
        "cadencia_drop": cadencia_drop,
    }


def add_derived_features(sdf: pd.DataFrame) -> pd.DataFrame:
    """Agrega features derivadas que dependen del orden cronológico de las sesiones."""
    sdf = sdf.sort_values("fecha").reset_index(drop=True)

    sdf["dias_descanso"] = sdf["fecha"].diff().dt.days
    sdf["duracion_min"] = sdf["duracion_seg"] / 60
    sdf["ritmo_min_km"] = sdf["ritmo_medio_seg"] / 60

    # Eficiencia
    sdf["ritmo_por_fc"] = sdf["ritmo_medio_seg"] / sdf["fc_media"]
    sdf["costo_cardiaco_km"] = sdf["fc_media"] / sdf["distancia_km"]
    sdf["ritmo_ajustado_desnivel"] = sdf["ritmo_medio_seg"] / (sdf["distancia_km"] + sdf["ascenso_m"] / 100)

    # Esfuerzo relativo vs. su propio historial (ventana de 4 sesiones previas)
    sdf["ritmo_roll4_prev"] = sdf["ritmo_medio_seg"].shift(1).rolling(4, min_periods=1).mean()
    sdf["fc_roll4_prev"] = sdf["fc_media"].shift(1).rolling(4, min_periods=1).mean()
    sdf["ritmo_rel_vs_hist"] = sdf["ritmo_medio_seg"] - sdf["ritmo_roll4_prev"]
    sdf["fc_rel_vs_hist"] = sdf["fc_media"] - sdf["fc_roll4_prev"]

    # Carga de entrenamiento (proxy tipo TRIMP) y acumulación temporal por fecha calendario
    sdf["carga_sesion"] = sdf["duracion_min"] * sdf["fc_media"]
    sdf = sdf.set_index("fecha")
    carga = sdf["carga_sesion"]
    sdf["carga_7d"] = carga.rolling("7D").sum()
    carga_28d = carga.rolling("28D").sum()
    sdf["ratio_carga_aguda_cronica"] = sdf["carga_7d"] / (carga_28d / 4)
    sdf["n_sesiones_7d"] = carga.rolling("7D").count()
    sdf = sdf.reset_index()

    # Tendencia (pendiente de una regresión simple sobre las últimas 5 sesiones)
    def rolling_slope(series, window=5):
        slopes = [np.nan] * len(series)
        for i in range(len(series)):
            y = series.iloc[max(0, i - window + 1): i + 1].values
            if len(y) >= 3:
                slopes[i] = np.polyfit(np.arange(len(y)), y, 1)[0]
        return slopes

    sdf["tendencia_ritmo"] = rolling_slope(sdf["ritmo_medio_seg"])
    sdf["tendencia_fc"] = rolling_slope(sdf["fc_media"])

    return sdf


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    rows = [build_session_row(p) for p in sorted(RAW_DIR.glob("*.csv"))]
    sdf = pd.DataFrame(rows)
    sdf = add_derived_features(sdf)
    out_path = PROCESSED_DIR / "dataset_sesiones_features.csv"
    sdf.to_csv(out_path, index=False)
    print(f"Dataset generado: {out_path}  ({sdf.shape[0]} sesiones, {sdf.shape[1]} columnas)")


if __name__ == "__main__":
    main()
