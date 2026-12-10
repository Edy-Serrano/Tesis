"""
Paso 6: Exportación del Ensamble Random Forest a ONNX y Benchmark de Inferencia.

Implementa la Sección 2.6 y 4.7 de la tesis:
1. Convierte el modelo Random Forest entrenado (Scikit-Learn) al formato abierto ONNX
   usando skl2onnx con zipmap=False (tensor float32 directo para máxima velocidad en el borde).
2. Verifica la paridad numérica exacta entre Scikit-Learn y ONNX Runtime sobre los
   32,549 flujos del conjunto de prueba independiente.
3. Compara la latencia de inferencia por flujo individual (simulando eventos en tiempo real
   de Suricata eve.json: promedio, p50, p95, p99) y el throughput en lote entre Scikit-Learn
   y ONNX Runtime, además del tamaño en disco y memoria RAM del proceso.
4. Genera metadatos del modelo (models/model_metadata.json), reporte JSON y figura a 300 DPI.
"""

from pathlib import Path
import ctypes
from ctypes import wintypes
import json
import platform
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

REPO_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
FIGURES_DIR = REPO_ROOT / "results" / "figures"
METRICS_DIR = REPO_ROOT / "results" / "metrics"


def get_process_rss_mb() -> float:
    """Obtiene la memoria RSS actual del proceso en MB (Windows/Linux)."""
    if sys.platform == "win32":
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return counters.WorkingSetSize / (1024 * 1024)
    return 0.0


def plot_benchmark(skl_lat_ms: np.ndarray, ort_lat_ms: np.ndarray, out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), dpi=300)

    # Panel 1: Latencia promedio y p95 por flujo (escala log o lineal clara)
    labels = ["Promedio", "Mediana (p50)", "Percentil 95 (p95)", "Percentil 99 (p99)"]
    skl_vals = [
        float(np.mean(skl_lat_ms)),
        float(np.percentile(skl_lat_ms, 50)),
        float(np.percentile(skl_lat_ms, 95)),
        float(np.percentile(skl_lat_ms, 99)),
    ]
    ort_vals = [
        float(np.mean(ort_lat_ms)),
        float(np.percentile(ort_lat_ms, 50)),
        float(np.percentile(ort_lat_ms, 95)),
        float(np.percentile(ort_lat_ms, 99)),
    ]

    x = np.arange(len(labels))
    w = 0.36
    b1 = axes[0].bar(x - w / 2, skl_vals, width=w, label="Scikit-Learn (Python)", color="#c0392b", edgecolor="#641e16")
    b2 = axes[0].bar(x + w / 2, ort_vals, width=w, label="ONNX Runtime (C++ Opt.)", color="#1b4f72", edgecolor="#154360")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5, rotation=12)
    axes[0].set_ylabel("Latencia por Flujo (ms) — Escala Log", fontsize=9.5, fontweight="bold")
    axes[0].set_title("Latencia de Inferencia por Flujo Individual", fontsize=10.5, fontweight="bold")
    axes[0].set_yscale("log")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_axisbelow(True)
    axes[0].legend(fontsize=8.5)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h * 1.12, f"{h:.3f}", ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Factor de aceleración (Speedup)
    speedups = [s / o if o > 0 else 0.0 for s, o in zip(skl_vals, ort_vals)]
    bars = axes[1].bar(labels, speedups, color="#1e8449", edgecolor="#145a32", width=0.52)
    axes[1].set_xticklabels(labels, fontsize=8.5, rotation=12)
    axes[1].set_ylabel("Aceleración (Veces más rápido — x)", fontsize=9.5, fontweight="bold")
    axes[1].set_title("Aceleración de ONNX Runtime vs. Scikit-Learn", fontsize=10.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1].set_axisbelow(True)
    axes[1].set_ylim(0, max(speedups) * 1.18)
    for bar in bars:
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + max(speedups) * 0.02, f"{h:.1f}x", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle(
        "Benchmark Preliminar de Inferencia en Borde: Scikit-Learn vs. ONNX Runtime (Línea Base PC)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    model_bundle_path = MODELS_DIR / "itd_random_forest.joblib"
    data_path = PROCESSED_DIR / "unsw_nb15_selected.joblib"
    if not model_bundle_path.exists() or not data_path.exists():
        print("[ERROR] Faltan artefactos de los Pasos 4 o 5.")
        return 1

    print("[1/5] Cargando modelo Random Forest y conjunto de prueba (32,549 flujos)...")
    model_bundle = joblib.load(model_bundle_path)
    rf_model = model_bundle["model"]
    selected_features = model_bundle["selected_features"]
    threshold_tau = float(model_bundle.get("threshold_tau", 0.575))
    n_features = len(selected_features)

    data_bundle = joblib.load(data_path)
    X_test = data_bundle["X_test"].astype(np.float32)

    print("[2/5] Exportando modelo a formato ONNX (zipmap=False)...")
    initial_type = [("float_input", FloatTensorType([None, n_features]))]
    onnx_model = convert_sklearn(
        rf_model,
        initial_types=initial_type,
        target_opset=15,
        options={id(rf_model): {"zipmap": False}},
    )
    onnx_path = MODELS_DIR / "itd_random_forest.onnx"
    with open(onnx_path, "wb") as f:
        f.write(onnx_model.SerializeToString())

    joblib_size_mb = model_bundle_path.stat().st_size / (1024 * 1024)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"      Tamaño .joblib: {joblib_size_mb:.2f} MB | Tamaño .onnx: {onnx_size_mb:.2f} MB")

    print("[3/5] Verificando paridad numérica exacta (Scikit-Learn vs. ONNX Runtime)...")
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    rss_before_ort = get_process_rss_mb()
    ort_session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    rss_after_ort = get_process_rss_mb()
    ort_ram_delta_mb = max(0.0, rss_after_ort - rss_before_ort)

    input_name = ort_session.get_inputs()[0].name
    output_names = [o.name for o in ort_session.get_outputs()]

    # Inferencia en lote completo (32,549 flujos)
    t0 = time.perf_counter()
    skl_probs = rf_model.predict_proba(X_test)[:, 1]
    skl_batch_sec = time.perf_counter() - t0

    t1 = time.perf_counter()
    ort_outputs = ort_session.run(None, {input_name: X_test})
    ort_probs = ort_outputs[1][:, 1]
    ort_batch_sec = time.perf_counter() - t1

    max_abs_diff = float(np.max(np.abs(skl_probs - ort_probs)))
    skl_preds = (skl_probs >= threshold_tau).astype(int)
    ort_preds = (ort_probs >= threshold_tau).astype(int)
    agreement_pct = float(100.0 * np.mean(skl_preds == ort_preds))

    print(f"      Diferencia máxima absoluta de probabilidad: {max_abs_diff:.8f}")
    print(f"      Coincidencia exacta de clasificación (tau={threshold_tau}): {agreement_pct:.4f}%")

    print("[4/5] Midiendo latencia por flujo individual (1,000 flujos secuenciales)...")
    n_bench = 1000
    # Warm-up
    for i in range(20):
        sample = X_test[i : i + 1]
        _ = ort_session.run(None, {input_name: sample})
        _ = rf_model.predict_proba(sample)

    skl_lat_ms = np.empty(n_bench, dtype=np.float64)
    ort_lat_ms = np.empty(n_bench, dtype=np.float64)

    # Desactivar paralelismo multihilo de sklearn para medición justa de 1 flujo
    rf_model.n_jobs = 1
    for i in range(n_bench):
        sample = X_test[i : i + 1]
        ts = time.perf_counter()
        _ = rf_model.predict_proba(sample)
        skl_lat_ms[i] = (time.perf_counter() - ts) * 1000.0

        to = time.perf_counter()
        _ = ort_session.run(None, {input_name: sample})
        ort_lat_ms[i] = (time.perf_counter() - to) * 1000.0

    speedup_mean = float(np.mean(skl_lat_ms) / np.mean(ort_lat_ms))

    print("[5/5] Guardando metadatos del modelo, reporte JSON y gráfica a 300 DPI...")
    plot_benchmark(skl_lat_ms, ort_lat_ms, FIGURES_DIR / "06_onnx_benchmark.png")

    metadata = {
        "model_file": "itd_random_forest.onnx",
        "selected_features": selected_features,
        "selected_indices": data_bundle["selected_indices"],
        "threshold_tau": threshold_tau,
        "input_name": input_name,
        "output_names": output_names,
        "onnx_opset": 15,
        "onnx_size_mb": round(onnx_size_mb, 3),
    }
    with open(MODELS_DIR / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    benchmark_report = {
        "environment_note": "Benchmark de línea base de software ejecutado en PC; la validación en ARMv8/BCM2712 se realizará al desplegar en Raspberry Pi 5.",
        "platform": platform.platform(),
        "processor": platform.processor(),
        "onnxruntime_version": ort.__version__,
        "model_artifacts": {
            "joblib_size_mb": round(joblib_size_mb, 3),
            "onnx_size_mb": round(onnx_size_mb, 3),
            "ort_session_ram_delta_mb": round(ort_ram_delta_mb, 2),
        },
        "numerical_parity_test_32549_flows": {
            "max_abs_prob_diff": max_abs_diff,
            "classification_agreement_pct": round(agreement_pct, 4),
            "threshold_tau": threshold_tau,
        },
        "batch_inference_32549_flows": {
            "sklearn_sec": round(skl_batch_sec, 4),
            "onnxruntime_sec": round(ort_batch_sec, 4),
            "onnx_throughput_flows_per_sec": round(len(X_test) / ort_batch_sec, 1),
        },
        "single_flow_latency_ms_1000_runs": {
            "sklearn_mean_ms": round(float(np.mean(skl_lat_ms)), 4),
            "sklearn_p50_ms": round(float(np.percentile(skl_lat_ms, 50)), 4),
            "sklearn_p95_ms": round(float(np.percentile(skl_lat_ms, 95)), 4),
            "sklearn_p99_ms": round(float(np.percentile(skl_lat_ms, 99)), 4),
            "onnx_mean_ms": round(float(np.mean(ort_lat_ms)), 4),
            "onnx_p50_ms": round(float(np.percentile(ort_lat_ms, 50)), 4),
            "onnx_p95_ms": round(float(np.percentile(ort_lat_ms, 95)), 4),
            "onnx_p99_ms": round(float(np.percentile(ort_lat_ms, 99)), 4),
            "speedup_factor_mean": round(speedup_mean, 2),
            "sub_millisecond_achieved": bool(np.mean(ort_lat_ms) < 1.0),
        },
    }
    with open(METRICS_DIR / "03_onnx_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2, ensure_ascii=False)

    print("\n=== RESUMEN PASO 6 (ONNX RUNTIME) ===")
    print(f"Modelo ONNX: {onnx_path} ({onnx_size_mb:.2f} MB) | Delta RAM sesión ORT: {ort_ram_delta_mb:.2f} MB")
    print(f"Paridad numérica: diff máx = {max_abs_diff:.2e} | coincidencia = {agreement_pct:.4f}%")
    print(
        f"Latencia por flujo (promedio): Scikit-Learn = {np.mean(skl_lat_ms):.4f} ms vs. "
        f"ONNX Runtime = {np.mean(ort_lat_ms):.4f} ms ({speedup_mean:.1f}x más rápido)"
    )
    print(f"Throughput en lote ONNX: {len(X_test) / ort_batch_sec:,.1f} flujos/segundo")
    return 0


if __name__ == "__main__":
    sys.exit(main())
