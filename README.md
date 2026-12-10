# Gateway Zero Trust Híbrido con Inspección TLS 1.3 y Machine Learning en Raspberry Pi 5

Repositorio oficial de código, experimentos y artefactos del proyecto de tesis:

> **Análisis del impacto en la detección de amenazas y rendimiento de red mediante la implementación de un Gateway Zero Trust híbrido con inspección TLS 1.3 y Machine Learning en Raspberry Pi 5**
>
> *Autor:* Edy Saul Serrano Arostegui — Universidad Nacional de Ingeniería (UNI), Facultad de Ciencias, Escuela Profesional de Ciencia de la Computación.

---

## Arquitectura de Tres Capas (Defensa en Profundidad)

El Gateway opera como un **Policy Enforcement Point (PEP)** autónomo alineado a **NIST SP 800-207**:

1. **Capa 1 — Visibilidad Criptográfica (Mitmproxy):** Proxy transparente en modo SSL/TLS Bridging para interceptar y desencriptar tráfico TLS 1.3 en memoria aprovechando las extensiones criptográficas ARMv8.2-A.
2. **Capa 2 — Filtrado Determinista por Firmas (Suricata + Hyperscan):** Inspección profunda de paquetes (DPI) multihilo (`runmode: workers`, afinidad a los 4 núcleos del SoC BCM2712) con reglas **Emerging Threats Open (ET Open)** y volcado de telemetría en `eve.json`.
3. **Capa 3 — Detección Inteligente de Amenazas (Módulo ITD / Machine Learning):** Clasificador por ensamble (**Random Forest**) entrenado sobre **UNSW-NB15** y exportado a **ONNX Runtime** para detectar anomalías y amenazas de Día Cero que evaden las firmas estáticas.

---

## Estructura del Repositorio

```text
Tesis/
├── ml_pipeline/
│   ├── 01_download_dataset.py        # Descarga automatizada de UNSW-NB15 (train + test)
│   └── 02_preprocess_and_select.py   # Limpieza, escalado robusto, One-Hot y selección Top-18
├── data/
│   ├── raw/                          # CSV originales de UNSW-NB15 (excluidos en .gitignore)
│   └── processed/                    # Preprocesador serializado y datos limpios
├── results/
│   ├── figures/                      # Gráficas a 300 DPI listas para el documento LaTeX
│   │   ├── 01_feature_importance.png
│   │   └── 02_class_distribution.png
│   └── metrics/                      # Reportes JSON/CSV reproducibles
│       ├── 01_preprocessing_summary.json
│       └── 01_feature_importances_full.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Requisitos e Instalación

```bash
pip install -r requirements.txt
```

---

## Paso 4: Preparación del Dataset UNSW-NB15 y Selección de Características

### Ejecución reproducible

```bash
# 1. Descargar archivos oficiales UNSW-NB15 en data/raw/
python ml_pipeline/01_download_dataset.py

# 2. Limpiar, escalar, codificar y seleccionar las Top-18 características
python ml_pipeline/02_preprocess_and_select.py
```

### Metodología Aplicada (Sección 5.6.1 de la Tesis)

1. **Limpieza y eliminación de redundancia:** Se unificaron los conjuntos oficiales `UNSW_NB15_training-set.csv` (175,341 flujos) y `UNSW_NB15_testing-set.csv` (82,332 flujos), sumando **257,673 registros brutos**. Se eliminó la columna identificadora `id`, se validó la ausencia de nulos/infinitos y se removieron **94,928 registros duplicados exactos** para evitar sobreestimación y fuga de datos entre particiones, resultando en **162,745 flujos únicos** (**85,722 benignos [52.67 %]** y **77,023 ataques [47.33 %]** distribuidos en las 9 familias de ataque).
2. **Partición estricta sin *data leakage*:** División **80 % entrenamiento (130,196 flujos) / 20 % prueba independiente (32,549 flujos)** estratificada por `attack_cat`.
3. **Transformación y escalado en el borde:**
   * **Variables numéricas (29 candidatas compatibles con telemetría del Gateway):** Escalado Robusto (`RobustScaler`: centrado por mediana $Q_2$ y escalado por rango intercuartílico $Q_3 - Q_1$) ajustado exclusivamente sobre el conjunto de entrenamiento para resistir valores atípicos (*outliers*).
   * **Variables nominales (`proto`, `service`, `state`):** Agrupación de categorías minoritarias bajo `other` y codificación **One-Hot**, generando un espacio inicial de **53 variables**.
4. **Selección de atributos (Top-18):** Mediante importancia de impureza de Gini sobre el conjunto de entrenamiento, se redujo el espacio de 53 a **18 características** óptimas (dentro del rango 15–20 definido en la tesis) para minimizar el costo computacional de inferencia en la Raspberry Pi 5.

### Top 18 Características Seleccionadas

| Posición | Característica | Importancia (Gini) | Posición | Característica | Importancia (Gini) |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | `sttl` | 0.1519 | 10 | `ct_srv_dst` | 0.0381 |
| 2 | `ct_state_ttl` | 0.0860 | 11 | `synack` | 0.0348 |
| 3 | `dload` | 0.0580 | 12 | `sbytes` | 0.0327 |
| 4 | `tcprtt` | 0.0552 | 13 | `ackdat` | 0.0307 |
| 5 | `dttl` | 0.0534 | 14 | `smean` | 0.0305 |
| 6 | `ct_dst_src_ltm` | 0.0530 | 15 | `ct_srv_src` | 0.0265 |
| 7 | `dmean` | 0.0501 | 16 | `rate` | 0.0220 |
| 8 | `dbytes` | 0.0434 | 17 | `sload` | 0.0219 |
| 9 | `dpkts` | 0.0420 | 18 | `state_INT` | 0.0199 |

### Gráficas Generadas

* **Importancia de variables (Top 18):** `results/figures/01_feature_importance.png`
* **Distribución de clases tras limpieza:** `results/figures/02_class_distribution.png`

---

## Próximos Pasos del Pipeline

* **Paso 5:** Entrenamiento y validación cruzada (5-Fold Stratified CV) del ensamble Random Forest (`n_estimators=100`, `max_depth=15`) + comparativa con clasificadores base + métricas por familia de ataque.
* **Paso 6:** Exportación a `.onnx` (`skl2onnx`) y verificación de paridad/latencia con `onnxruntime`.
* **Paso 7:** Implementación del daemon `itd_daemon.py` con lector asíncrono de `eve.json` y modo `--dry-run`.
