"""
Paso 4 (Parte 2): Limpieza, Preprocesamiento y Selección de Características (UNSW-NB15).

Implementa el pipeline definido en la Sección 5.6.1 de la tesis:
1. Carga y unificación de los conjuntos oficiales UNSW-NB15 (training + testing).
2. Limpieza de valores nulos, infinitos y duplicados exactos.
3. División estricta 80% entrenamiento / 20% prueba estratificada por categoría de ataque
   (prevención de fuga de información / data leakage).
4. Agrupación controlada de variables categóricas (proto, service, state) para mantener
   baja dimensionalidad en el borde (Raspberry Pi 5) + codificación One-Hot.
5. Escalado Robusto (RobustScaler: mediana y rango intercuartílico Q3 - Q1) ajustado
   exclusivamente sobre entrenamiento.
6. Selección de las Top-18 características de mayor poder discriminativo (dentro del rango
   15-20 especificado en la tesis) restringidas al subconjunto extraíble/calculable en el borde.
7. Exportación de artefactos procesados, resumen JSON y gráficos a 300 DPI para la tesis.
"""

from pathlib import Path
import json
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
METRICS_DIR = REPO_ROOT / "results" / "metrics"

RANDOM_STATE = 42
TOP_K_FEATURES = 18

# Subconjunto de variables numéricas de UNSW-NB15 compatibles con telemetría de red
# (Suricata eve.json + contadores de ventana de flujo en el Gateway Zero Trust)
EDGE_NUMERIC_CANDIDATES = [
    "dur",
    "spkts",
    "dpkts",
    "sbytes",
    "dbytes",
    "rate",
    "sttl",
    "dttl",
    "sload",
    "dload",
    "sinpkt",
    "dinpkt",
    "tcprtt",
    "synack",
    "ackdat",
    "smean",
    "dmean",
    "trans_depth",
    "response_body_len",
    "ct_srv_src",
    "ct_state_ttl",
    "ct_dst_ltm",
    "ct_src_dport_ltm",
    "ct_dst_sport_ltm",
    "ct_dst_src_ltm",
    "ct_flw_http_mthd",
    "ct_src_ltm",
    "ct_srv_dst",
    "is_sm_ips_ports",
]

# Variables nominales clave en flujos de red (codificadas con One-Hot tras agrupar rarezas)
EDGE_CATEGORICAL_CANDIDATES = ["proto", "service", "state"]

# Categorías principales a conservar explícitamente para evitar explosión dimensional
TOP_CATEGORIES = {
    "proto": ["tcp", "udp", "unas", "arp", "ospf", "sctp", "icmp"],
    "service": ["-", "dns", "http", "smtp", "ftp-data", "ftp", "ssh", "pop3", "ssl"],
    "state": ["FIN", "INT", "CON", "REQ", "RST"],
}


def simplify_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col, allowed in TOP_CATEGORIES.items():
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].where(df[col].isin(allowed), other="other")
    return df


def plot_feature_importance(imp_df: pd.DataFrame, out_path: Path) -> None:
    top = imp_df.head(TOP_K_FEATURES).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=300)
    colors = ["#1b4f72" if i >= len(top) - 5 else "#2e86c1" for i in range(len(top))]
    bars = ax.barh(top["feature"], top["importance"], color=colors, edgecolor="#154360", linewidth=0.5)
    ax.set_xlabel("Importancia Relativa (Criterio de Impureza de Gini)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Característica Seleccionada", fontsize=10, fontweight="bold")
    ax.set_title(
        f"Top {TOP_K_FEATURES} Características Seleccionadas de UNSW-NB15 para el Módulo ITD",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for bar in bars:
        w = bar.get_width()
        ax.text(w + 0.002, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8)
    ax.set_xlim(0, top["importance"].max() * 1.16)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_attack_distribution(df: pd.DataFrame, out_path: Path) -> None:
    counts = df["attack_cat"].value_counts()
    fig, ax = plt.subplots(figsize=(9, 5.2), dpi=300)
    colors = ["#1e8449" if cat == "Normal" else "#922b21" for cat in counts.index]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="#2c3e50", linewidth=0.5)
    ax.set_ylabel("Cantidad de Flujos", fontsize=10, fontweight="bold")
    ax.set_xlabel("Categoría de Tráfico (UNSW-NB15 Limpio)", fontsize=10, fontweight="bold")
    ax.set_title("Distribución de Tráfico Benigno y Familias de Ataque tras Limpieza", fontsize=11.5, fontweight="bold", pad=12)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + counts.max() * 0.012, f"{int(h):,}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, counts.max() * 1.13)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    train_csv = RAW_DIR / "UNSW_NB15_training-set.csv"
    test_csv = RAW_DIR / "UNSW_NB15_testing-set.csv"
    if not train_csv.exists() or not test_csv.exists():
        print("[ERROR] No se encontraron los CSV en data/raw/. Ejecuta primero 01_download_dataset.py.")
        return 1

    print("[1/6] Cargando archivos oficiales UNSW-NB15...")
    df_tr_raw = pd.read_csv(train_csv)
    df_te_raw = pd.read_csv(test_csv)
    raw_total = len(df_tr_raw) + len(df_te_raw)

    df = pd.concat([df_tr_raw, df_te_raw], ignore_index=True)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    print(f"      Registros brutos totales: {raw_total:,} ({df.shape[1]} columnas)")

    print("[2/6] Limpiando nulos, infinitos y duplicados exactos...")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    nulls_before = int(df.isna().sum().sum())
    df.dropna(inplace=True)
    before_dedup = len(df)
    df.drop_duplicates(inplace=True)
    duplicates_removed = before_dedup - len(df)
    df.reset_index(drop=True, inplace=True)

    df["attack_cat"] = df["attack_cat"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)
    print(f"      Nulos eliminados: {nulls_before:,} | Duplicados eliminados: {duplicates_removed:,}")
    print(f"      Registros limpios finales: {len(df):,}")

    # Graficar distribución de clases limpias
    plot_attack_distribution(df, FIGURES_DIR / "02_class_distribution.png")

    print("[3/6] División estricta 80% entrenamiento / 20% prueba (estratificada por attack_cat)...")
    feature_cols = EDGE_NUMERIC_CANDIDATES + EDGE_CATEGORICAL_CANDIDATES
    X = simplify_categoricals(df[feature_cols])
    y = df["label"].values
    attack_cat = df["attack_cat"].values

    X_train_raw, X_test_raw, y_train, y_test, cat_train, cat_test = train_test_split(
        X,
        y,
        attack_cat,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=attack_cat,
    )
    print(f"      Train: {len(X_train_raw):,} flujos | Test: {len(X_test_raw):,} flujos")

    print("[4/6] Aplicando RobustScaler (numéricas) + OneHotEncoder (categóricas) solo sobre Train...")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), EDGE_NUMERIC_CANDIDATES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                EDGE_CATEGORICAL_CANDIDATES,
            ),
        ],
        remainder="drop",
    )

    X_train_enc = preprocessor.fit_transform(X_train_raw)
    X_test_enc = preprocessor.transform(X_test_raw)

    # Nombres limpios de columnas transformadas
    num_names = list(EDGE_NUMERIC_CANDIDATES)
    cat_encoder = preprocessor.named_transformers_["cat"]
    cat_names = list(cat_encoder.get_feature_names_out(EDGE_CATEGORICAL_CANDIDATES))
    all_feature_names = num_names + cat_names

    print(f"      Espacio codificado inicial: {len(all_feature_names)} variables")

    print(f"[5/6] Calculando importancia de variables (Gini) para seleccionar Top {TOP_K_FEATURES}...")
    selector_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    selector_rf.fit(X_train_enc, y_train)

    imp_df = (
        pd.DataFrame({"feature": all_feature_names, "importance": selector_rf.feature_importances_})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    selected_features = imp_df.head(TOP_K_FEATURES)["feature"].tolist()
    selected_indices = [all_feature_names.index(f) for f in selected_features]

    X_train_sel = X_train_enc[:, selected_indices].astype(np.float32)
    X_test_sel = X_test_enc[:, selected_indices].astype(np.float32)

    plot_feature_importance(imp_df, FIGURES_DIR / "01_feature_importance.png")

    print("[6/6] Guardando conjuntos procesados, preprocesador y reportes...")
    joblib.dump(
        {
            "X_train": X_train_sel,
            "y_train": y_train,
            "cat_train": cat_train,
            "X_test": X_test_sel,
            "y_test": y_test,
            "cat_test": cat_test,
            "selected_features": selected_features,
            "selected_indices": selected_indices,
            "all_feature_names": all_feature_names,
        },
        PROCESSED_DIR / "unsw_nb15_selected.joblib",
        compress=3,
    )
    joblib.dump(preprocessor, PROCESSED_DIR / "preprocessor.joblib", compress=3)

    summary = {
        "dataset": "UNSW-NB15 (Training + Testing oficiales)",
        "raw_rows_total": raw_total,
        "null_values_found": nulls_before,
        "duplicates_removed": duplicates_removed,
        "clean_rows_total": int(len(df)),
        "train_rows": int(len(X_train_raw)),
        "test_rows": int(len(X_test_raw)),
        "split_ratio": "80% entrenamiento / 20% prueba (estratificado por attack_cat)",
        "candidate_numeric_features": len(EDGE_NUMERIC_CANDIDATES),
        "candidate_categorical_features": EDGE_CATEGORICAL_CANDIDATES,
        "encoded_features_before_selection": len(all_feature_names),
        "selected_features_count": TOP_K_FEATURES,
        "selected_features": [
            {"rank": int(i + 1), "feature": row["feature"], "gini_importance": round(float(row["importance"]), 6)}
            for i, row in imp_df.head(TOP_K_FEATURES).iterrows()
        ],
        "class_distribution_clean": {
            "Normal (0)": int((df["label"] == 0).sum()),
            "Ataque (1)": int((df["label"] == 1).sum()),
        },
        "attack_categories_clean": {k: int(v) for k, v in df["attack_cat"].value_counts().items()},
    }

    with open(METRICS_DIR / "01_preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    imp_df.to_csv(METRICS_DIR / "01_feature_importances_full.csv", index=False)

    print("\n=== RESUMEN PASO 4 ===")
    print(f"Filas limpias: {len(df):,} (Train: {len(X_train_raw):,} | Test: {len(X_test_raw):,})")
    print(f"Top {TOP_K_FEATURES} características seleccionadas:")
    for item in summary["selected_features"]:
        print(f"  {item['rank']:2d}. {item['feature']:<22} (Gini = {item['gini_importance']:.4f})")
    print("\nArtefactos generados:")
    print(f"  - {PROCESSED_DIR / 'unsw_nb15_selected.joblib'}")
    print(f"  - {PROCESSED_DIR / 'preprocessor.joblib'}")
    print(f"  - {METRICS_DIR / '01_preprocessing_summary.json'}")
    print(f"  - {FIGURES_DIR / '01_feature_importance.png'}")
    print(f"  - {FIGURES_DIR / '02_class_distribution.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
