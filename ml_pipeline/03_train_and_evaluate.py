"""
Paso 5: Entrenamiento, Validación Cruzada (5-Fold Stratified CV) y Evaluación del Ensamble.

Implementa la Sección 5.6.2 de la tesis:
- Modelo propuesto: Random Forest (n_estimators=100, max_depth=15).
- Modelos base de contraste: Regresión Logística y Árbol de Decisión único (max_depth=15),
  para evidenciar empíricamente la superioridad del aprendizaje por ensamble (SPARK-HUNT).
- Validación cruzada estratificada de 5 particiones sobre el 80% de entrenamiento.
- Evaluación final sobre el 20% de prueba independiente (sin fuga de información):
  Accuracy, Precision, Recall, F1-Score, FPR, ROC-AUC, Matriz de Confusión y tasa de
  detección desglosada por las 9 familias de ataque de UNSW-NB15.
- Exportación del modelo entrenado (.joblib), reportes JSON/CSV y 3 figuras a 300 DPI.
"""

from pathlib import Path
import json
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.tree import DecisionTreeClassifier

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
METRICS_DIR = REPO_ROOT / "results" / "metrics"

RANDOM_STATE = 42


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fpr),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
    }


def plot_confusion_matrix(cm: np.ndarray, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 5.4), dpi=300)
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = ["Benigno (0)", "Ataque (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=classes,
        yticklabels=classes,
        ylabel="Etiqueta Real",
        xlabel="Predicción del Modelo (Random Forest)",
        title="Matriz de Confusión — Conjunto de Prueba Independiente (20%)",
    )
    ax.title.set_fontweight("bold")
    ax.xaxis.label.set_fontweight("bold")
    ax.yaxis.label.set_fontweight("bold")

    total = cm.sum()
    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            pct = 100.0 * cm[i, j] / total
            color = "white" if cm[i, j] > thresh else "#1b2631"
            ax.text(
                j,
                i,
                f"{cm[i, j]:,}\n({pct:.2f}%)",
                ha="center",
                va="center",
                color=color,
                fontsize=11,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_roc_comparison(roc_data: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 5.6), dpi=300)
    palette = {
        "Random Forest (Ensamble Propuesto)": ("#1b4f72", "-", 2.4),
        "Decision Tree (Árbol Único)": ("#d35400", "--", 1.8),
        "Logistic Regression (Lineal)": ("#7f8c8d", ":", 1.8),
    }
    for name, (fpr_arr, tpr_arr, auc_val) in roc_data.items():
        color, ls, lw = palette.get(name, ("#2c3e50", "-", 1.8))
        ax.plot(fpr_arr, tpr_arr, label=f"{name} (AUC = {auc_val:.4f})", color=color, linestyle=ls, linewidth=lw)

    ax.plot([0, 1], [0, 1], color="#bdc3c7", linestyle="--", linewidth=1.0, label="Clasificador Aleatorio (AUC = 0.5000)")
    ax.set_xlabel("Tasa de Falsos Positivos (FPR)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Tasa de Verdaderos Positivos (Recall / TPR)", fontsize=10, fontweight="bold")
    ax.set_title("Curvas ROC Comparativas sobre UNSW-NB15 (Prueba 20%)", fontsize=11.5, fontweight="bold", pad=12)
    ax.legend(loc="lower right", fontsize=8.8, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_attack_category_recall(cat_df: pd.DataFrame, out_path: Path) -> None:
    attacks = cat_df[cat_df["category"] != "Normal"].sort_values("detection_rate_pct", ascending=True)
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=300)
    colors = ["#1e8449" if v >= 85.0 else ("#d4ac0d" if v >= 70.0 else "#c0392b") for v in attacks["detection_rate_pct"]]
    bars = ax.barh(attacks["category"], attacks["detection_rate_pct"], color=colors, edgecolor="#2c3e50", linewidth=0.5)
    ax.axvline(85.0, color="#1b4f72", linestyle="--", linewidth=1.2, label="Umbral Hipótesis H.E.3 (85%)")
    ax.set_xlabel("Tasa de Detección / Recall (%)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Familia de Ataque (UNSW-NB15)", fontsize=10, fontweight="bold")
    ax.set_title("Tasa de Detección del Ensamble Random Forest por Familia de Ataque", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlim(0, 112)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", fontsize=9)
    for bar, (_, row) in zip(bars, attacks.iterrows()):
        w = bar.get_width()
        ax.text(
            w + 1.2,
            bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}% ({int(row['detected'])}/{int(row['total'])})",
            va="center",
            fontsize=8.3,
        )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    data_path = PROCESSED_DIR / "unsw_nb15_selected.joblib"
    if not data_path.exists():
        print("[ERROR] No existe unsw_nb15_selected.joblib. Ejecuta primero 02_preprocess_and_select.py.")
        return 1

    print("[1/5] Cargando conjuntos procesados (Top 18 características)...")
    bundle = joblib.load(data_path)
    X_train = bundle["X_train"]
    y_train = bundle["y_train"]
    X_test = bundle["X_test"]
    y_test = bundle["y_test"]
    cat_test = bundle["cat_test"]
    selected_features = bundle["selected_features"]
    print(f"      Train: {X_train.shape} | Test: {X_test.shape}")

    models = {
        "Random Forest (Ensamble Propuesto)": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Decision Tree (Árbol Único)": DecisionTreeClassifier(
            max_depth=15,
            random_state=RANDOM_STATE,
        ),
        "Logistic Regression (Lineal)": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    comparison_rows = []
    detailed_results = {}
    roc_data = {}
    rf_model = None
    rf_pred = None

    print("[2/5] Ejecutando 5-Fold Stratified Cross-Validation y evaluación en Test (20%)...")
    for name, clf in models.items():
        print(f"   -> Evaluando: {name}")
        t0 = time.perf_counter()
        cv_res = cross_validate(clf, X_train, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        cv_time = time.perf_counter() - t0

        t1 = time.perf_counter()
        clf.fit(X_train, y_train)
        fit_time = time.perf_counter() - t1

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]
        test_metrics = compute_metrics(y_test, y_pred, y_prob)

        fpr_arr, tpr_arr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr_arr, tpr_arr, test_metrics["roc_auc"])

        cv_summary = {
            metric: {
                "mean": float(np.mean(cv_res[f"test_{metric}"])),
                "std": float(np.std(cv_res[f"test_{metric}"])),
            }
            for metric in scoring
        }

        detailed_results[name] = {
            "cv_5fold": cv_summary,
            "cv_elapsed_sec": round(cv_time, 2),
            "fit_elapsed_sec": round(fit_time, 2),
            "test_20pct": test_metrics,
        }

        comparison_rows.append(
            {
                "Modelo": name,
                "CV_F1_Mean": round(cv_summary["f1"]["mean"], 4),
                "CV_F1_Std": round(cv_summary["f1"]["std"], 4),
                "Test_Accuracy": round(test_metrics["accuracy"], 4),
                "Test_Precision": round(test_metrics["precision"], 4),
                "Test_Recall": round(test_metrics["recall"], 4),
                "Test_F1": round(test_metrics["f1_score"], 4),
                "Test_FPR": round(test_metrics["fpr"], 4),
                "Test_ROC_AUC": round(test_metrics["roc_auc"], 4),
                "Train_Time_s": round(fit_time, 2),
            }
        )

        if name.startswith("Random Forest"):
            rf_model = clf
            rf_pred_default = y_pred
            rf_prob_test = y_prob

    print("[2.5/5] Calibrando umbral operativo tau* sobre 5-Fold CV (sin tocar Test 20%)...")
    oof_probs = cross_val_predict(
        RandomForestClassifier(n_estimators=100, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1),
        X_train,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    best_tau = 0.50
    best_f1_under_fpr = -1.0
    for tau in np.linspace(0.50, 0.90, 81):
        oof_pred_tau = (oof_probs >= tau).astype(int)
        tn_v, fp_v, fn_v, tp_v = confusion_matrix(y_train, oof_pred_tau).ravel()
        fpr_v = fp_v / (fp_v + tn_v)
        f1_v = f1_score(y_train, oof_pred_tau)
        if fpr_v <= 0.045 and f1_v > best_f1_under_fpr:
            best_f1_under_fpr = f1_v
            best_tau = float(round(tau, 4))

    rf_pred = (rf_prob_test >= best_tau).astype(int)
    rf_cal_metrics = compute_metrics(y_test, rf_pred, rf_prob_test)
    detailed_results["Random Forest (Umbral Calibrado tau*)"] = {
        "threshold_tau": best_tau,
        "calibration_rule": "Max F1 sujeto a FPR <= 4.5% sobre probabilidades out-of-fold (5-Fold CV en Train 80%)",
        "test_20pct": rf_cal_metrics,
    }
    comparison_rows.insert(
        1,
        {
            "Modelo": f"Random Forest (Calibrado tau={best_tau:.2f})",
            "CV_F1_Mean": round(best_f1_under_fpr, 4),
            "CV_F1_Std": detailed_results["Random Forest (Ensamble Propuesto)"]["cv_5fold"]["f1"]["std"],
            "Test_Accuracy": round(rf_cal_metrics["accuracy"], 4),
            "Test_Precision": round(rf_cal_metrics["precision"], 4),
            "Test_Recall": round(rf_cal_metrics["recall"], 4),
            "Test_F1": round(rf_cal_metrics["f1_score"], 4),
            "Test_FPR": round(rf_cal_metrics["fpr"], 4),
            "Test_ROC_AUC": round(rf_cal_metrics["roc_auc"], 4),
            "Train_Time_s": detailed_results["Random Forest (Ensamble Propuesto)"]["fit_elapsed_sec"],
        },
    )

    print("[3/5] Calculando detección desglosada por familia de ataque (Random Forest)...")
    cat_records = []
    for cat in sorted(np.unique(cat_test)):
        mask = cat_test == cat
        total_cat = int(mask.sum())
        if cat == "Normal":
            correct = int((rf_pred[mask] == 0).sum())
            rate = 100.0 * correct / total_cat
            cat_records.append(
                {
                    "category": cat,
                    "total": total_cat,
                    "detected": correct,
                    "detection_rate_pct": round(rate, 2),
                    "note": "Especificidad (TNR)",
                }
            )
        else:
            detected = int((rf_pred[mask] == 1).sum())
            rate = 100.0 * detected / total_cat
            cat_records.append(
                {
                    "category": cat,
                    "total": total_cat,
                    "detected": detected,
                    "detection_rate_pct": round(rate, 2),
                    "note": "Sensibilidad (Recall)",
                }
            )
    cat_df = pd.DataFrame(cat_records)

    print("[4/5] Generando gráficas a 300 DPI para la tesis...")
    rf_cm = confusion_matrix(y_test, rf_pred)
    plot_confusion_matrix(rf_cm, FIGURES_DIR / "03_confusion_matrix.png")
    plot_roc_comparison(roc_data, FIGURES_DIR / "04_roc_curve_comparison.png")
    plot_attack_category_recall(cat_df, FIGURES_DIR / "05_attack_category_recall.png")

    print("[5/5] Guardando modelo Random Forest y reportes JSON/CSV...")
    model_path = MODELS_DIR / "itd_random_forest.joblib"
    joblib.dump(
        {
            "model": rf_model,
            "selected_features": selected_features,
            "threshold_tau": best_tau,
            "hyperparameters": {"n_estimators": 100, "max_depth": 15, "random_state": RANDOM_STATE},
        },
        model_path,
        compress=3,
    )

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(METRICS_DIR / "02_model_comparison.csv", index=False)
    cat_df.to_csv(METRICS_DIR / "02_attack_category_recall.csv", index=False)

    rf_metrics = rf_cal_metrics
    report = {
        "selected_features_count": len(selected_features),
        "selected_features": selected_features,
        "calibrated_threshold_tau": best_tau,
        "models": detailed_results,
        "per_category_test_rf": cat_records,
        "hypothesis_he3_check": {
            "threshold_tau_used": best_tau,
            "target_recall_min": 0.85,
            "achieved_recall": round(rf_metrics["recall"], 4),
            "target_fpr_max": 0.05,
            "achieved_fpr": round(rf_metrics["fpr"], 4),
            "meets_he3_offline_criteria": bool(rf_metrics["recall"] >= 0.85 and rf_metrics["fpr"] < 0.05),
        },
    }
    with open(METRICS_DIR / "02_training_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN COMPARATIVO (TEST 20% INDEPENDIENTE) ===")
    print(comp_df.to_string(index=False))
    print("\n=== DETECCIÓN POR CATEGORÍA (RANDOM FOREST) ===")
    print(cat_df.to_string(index=False))
    print("\n=== VERIFICACIÓN PRELIMINAR H.E.3 ===")
    print(json.dumps(report["hypothesis_he3_check"], indent=2))
    print(f"\nModelo guardado en: {model_path} ({model_path.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
