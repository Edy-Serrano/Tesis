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
│   ├── 01_download_dataset.py           # Descarga automatizada de UNSW-NB15 (train + test)
│   ├── 02_preprocess_and_select.py      # Limpieza, escalado robusto, One-Hot y selección Top-18
│   ├── 03_train_and_evaluate.py         # 5-Fold CV, calibración tau*, comparativa y evaluación Test 20%
│   └── 04_export_and_benchmark_onnx.py  # Conversión a ONNX (skl2onnx), paridad y benchmark de latencia
├── itd_daemon/
│   ├── itd_daemon.py                    # Daemon Capa 3 (lector eve.json + ONNX Runtime + iptables)
│   ├── generate_eve_sample.py           # Generador de eve_sample.json para pruebas en PC
│   └── eve_sample.json                  # Muestra Suricata EVE JSON (1 alerta L2 + 7 benignos + 8 ataques)
├── configs/
│   ├── suricata_gateway.yaml            # Configuración Suricata (workers, cpu-affinity 0-3, eve-log)
│   ├── setup_gateway_iptables.sh        # Script NAT + redirección transparente 80/443 -> 8080
│   └── itd-daemon.service               # Unidad systemd para despliegue continuo en Raspberry Pi 5
├── models/
│   ├── itd_random_forest.joblib         # Modelo Random Forest entrenado (Scikit-Learn)
│   ├── itd_random_forest.onnx           # Grafo optimizado para inferencia en borde (ONNX Runtime)
│   └── model_metadata.json              # Metadatos del modelo (features, umbral tau*, tensores)
├── data/
│   ├── raw/                             # CSV originales de UNSW-NB15 (excluidos en .gitignore)
│   └── processed/                       # Preprocesador serializado y datos limpios
├── results/
│   ├── figures/                         # Gráficas a 300 DPI listas para el documento LaTeX
│   │   ├── 01_feature_importance.png
│   │   ├── 02_class_distribution.png
│   │   ├── 03_confusion_matrix.png
│   │   ├── 04_roc_curve_comparison.png
│   │   ├── 05_attack_category_recall.png
│   │   └── 06_onnx_benchmark.png
│   └── metrics/                         # Reportes JSON/CSV reproducibles
│       ├── 01_preprocessing_summary.json
│       ├── 01_feature_importances_full.csv
│       ├── 02_training_evaluation.json
│       ├── 02_model_comparison.csv
│       ├── 02_attack_category_recall.csv
│       ├── 03_onnx_benchmark.json
│       └── 04_itd_dryrun_alerts.jsonl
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

## Paso 5: Entrenamiento, Validación Cruzada y Evaluación del Ensamble

### Ejecución reproducible

```bash
python ml_pipeline/03_train_and_evaluate.py
```

### Metodología Aplicada (Sección 5.6.2 de la Tesis)

* **Modelo propuesto:** Ensamble **Random Forest** (`n_estimators=100`, `max_depth=15`), validado mediante **5-Fold Stratified Cross-Validation** sobre el 80 % de entrenamiento (130,196 flujos).
* **Modelos base de contraste:** Árbol de Decisión único (`max_depth=15`) y Regresión Logística, para evidenciar empíricamente la reducción de varianza y falsos positivos del ensamble (alineado a SPARK-HUNT).
* **Calibración del umbral operativo ($\tau^*$):** Siguiendo la Ecuación de la Sección 2.5.2 ($\hat{y}_{\text{RF}} = I(\hat{P}(y=1\mid\mathbf{x}) \ge \tau)$), se calibró $\tau^* = 0.575$ utilizando exclusivamente las probabilidades *out-of-fold* de la validación cruzada (sin tocar el 20 % de prueba), maximizando F1 sujeto a $\text{FPR} \le 4.5\%$.

### Resultados Comparativos sobre el Conjunto de Prueba Independiente (20 % — 32,549 flujos)

| Modelo | CV F1 (5-Fold) | Accuracy | Precision | Recall | F1-Score | FPR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Umbral $\tau = 0.50$)** | 0.9116 ± 0.0021 | 91.73 % | 91.97 % | 90.43 % | **91.19 %** | 7.09 % | **0.9811** |
| **Random Forest (Calibrado $\tau^* = 0.575$)** | 0.9047 ± 0.0021 | 91.39 % | **94.71 %** | **86.65 %** | 90.50 % | **4.35 %** | **0.9811** |
| Decision Tree (Árbol Único) | 0.9041 ± 0.0023 | 91.36 % | 91.90 % | 89.66 % | 90.76 % | 7.10 % | 0.9694 |
| Logistic Regression (Lineal) | 0.8404 ± 0.0015 | 82.98 % | 75.72 % | 94.27 % | 83.98 % | 27.16 % | 0.9128 |

> **Verificación preliminar de Hipótesis H.E.3 (validación offline):** Con $\tau^* = 0.575$, el ensamble alcanza un **Recall de 86.65 %** ($\ge 85\%$) manteniendo una **FPR de 4.35 %** ($< 5\%$) y una **Precision de 94.71 %**.

### Tasa de Detección por Familia de Ataque (Random Forest, $\tau^* = 0.575$)

| Categoría | Flujos en Test | Detectados | Tasa (%) | Métrica |
| :--- | :---: | :---: | :---: | :--- |
| `Backdoor` | 376 | 376 | **100.00 %** | Sensibilidad (Recall) |
| `Worms` | 34 | 34 | **100.00 %** | Sensibilidad (Recall) |
| `Generic` | 1,520 | 1,514 | **99.61 %** | Sensibilidad (Recall) |
| `Reconnaissance` | 1,998 | 1,982 | **99.20 %** | Sensibilidad (Recall) |
| `DoS` | 1,100 | 1,084 | **98.55 %** | Sensibilidad (Recall) |
| `Exploits` | 5,487 | 5,337 | **97.27 %** | Sensibilidad (Recall) |
| `Shellcode` | 291 | 278 | **95.53 %** | Sensibilidad (Recall) |
| `Analysis` | 407 | 338 | **83.05 %** | Sensibilidad (Recall) |
| `Fuzzers` | 4,192 | 2,405 | **57.37 %** | Sensibilidad (Recall) |
| `Normal` | 17,144 | 16,399 | **95.65 %** | Especificidad (TNR) |

### Gráficas Generadas (Paso 5)

* **Matriz de Confusión:** `results/figures/03_confusion_matrix.png`
* **Curvas ROC comparativas:** `results/figures/04_roc_curve_comparison.png`
* **Detección por familia de ataque:** `results/figures/05_attack_category_recall.png`

---

## Paso 6: Exportación a ONNX y Benchmark de Inferencia (Línea Base de Software)

### Ejecución reproducible

```bash
python ml_pipeline/04_export_and_benchmark_onnx.py
```

### Resultados de Conversión y Paridad Numérica

* **Artefacto exportado:** `models/itd_random_forest.onnx` (**10.92 MB**, opset 15, `zipmap=False` para salida directa de tensor `float32`).
* **Paridad exacta sobre los 32,549 flujos de prueba:**
  * Diferencia máxima absoluta de probabilidad: `7.21e-07`
  * Coincidencia exacta de clasificación ($\tau^* = 0.575$): **100.0000 %**
* **Throughput en lote (ONNX Runtime):** **110,124.3 flujos/segundo**.

### Latencia por Flujo Individual (1,000 inferencias secuenciales — Línea Base PC)

| Motor de Inferencia | Promedio (ms) | Mediana p50 (ms) | Percentil p95 (ms) | Percentil p99 (ms) | Aceleración |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Scikit-Learn (Python) | 7.3020 | 7.1210 | 8.3100 | 9.8360 | 1.0x |
| **ONNX Runtime (C++ Opt.)** | **0.1330** | **0.1336** | **0.1770** | **0.2036** | **54.9x** |

> *Nota metodológica:* Estas mediciones establecen la línea base de software en PC (verificando inferencia sub-milisegundo y equivalencia numérica total). La validación de latencia y ocupación de CPU sobre arquitectura ARMv8.2-A (SoC BCM2712) se ejecutará al desplegar el artefacto `.onnx` en la Raspberry Pi 5.

### Gráfica Generada (Paso 6)

* **Comparativa de latencia y aceleración ONNX Runtime:** `results/figures/06_onnx_benchmark.png`

---

## Paso 7: Módulo ITD (Daemon Capa 3) y Validación en Modo `--dry-run`

El demonio `itd_daemon/itd_daemon.py` implementa la integración desacoplada descrita en las Secciones 2.5.3 y 5.5 de la tesis:

1. Lee el flujo JSON de Suricata (`eve.json`) de forma asíncrona (`--follow` en Raspberry Pi 5, o `--once` para validación reproducible).
2. Registra los `flow_id` que ya activaron firma en Capa 2 (`event_type: "alert"`) y los omite en Capa 3 (lógica híbrida en cascada).
3. Para flujos sin alerta de firma (`event_type: "flow"`), construye el vector normalizado con `preprocessor.joblib`, ejecuta `session.run()` sobre `itd_random_forest.onnx` y, si $\hat{P}(\text{ataque}) \ge 0.575$, registra la alerta en JSONL y dispara `sudo iptables -I FORWARD -s <IP> -j DROP`.

### Ejecución de prueba en PC (`--dry-run`)

```bash
# 1. Generar muestra realista de Suricata EVE JSON desde UNSW-NB15
python itd_daemon/generate_eve_sample.py

# 2. Ejecutar el Módulo ITD en modo simulación (sin modificar iptables)
python itd_daemon/itd_daemon.py --eve itd_daemon/eve_sample.json --once --dry-run
```

### Resultado de la Verificación en PC

* **Eventos leídos:** 16 (1 alerta previa de Capa 2 + 7 flujos benignos + 8 ataques de distintas familias).
* **Flujos omitidos por Capa 2:** 1/1 (confirmando la cascada híbrida).
* **Flujos evaluados por Capa 3 (ONNX):** 14 → **7/7 benignos** clasificados correctamente como limpios y **7/7 ataques** (`DoS`, `Reconnaissance`, `Backdoor`, `Generic`, `Shellcode`, `Worms`, `Analysis`) detectados con alertas JSONL y comandos `iptables` generados en `results/metrics/04_itd_dryrun_alerts.jsonl`.
* **Latencia promedio de inferencia ONNX en el daemon:** **0.1808 ms** por flujo.

---

## Despliegue en Raspberry Pi 5 (Fase de Hardware)

```bash
# 1. Aplicar enrutamiento NAT y redirección transparente (Capa 1)
sudo bash configs/setup_gateway_iptables.sh

# 2. Copiar configuración de Suricata (Capa 2) y actualizar reglas ET Open
sudo cp configs/suricata_gateway.yaml /usr/local/etc/suricata/suricata.yaml
sudo suricata-update

# 3. Instalar y habilitar el servicio del Módulo ITD (Capa 3)
sudo cp configs/itd-daemon.service /etc/systemd/system/
sudo systemctl enable --now itd-daemon.service
```
