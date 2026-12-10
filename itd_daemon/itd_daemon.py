"""
Paso 7: Módulo de Detección Inteligente de Amenazas (ITD) — Capa 3 del Gateway Zero Trust.

Daemon ligero en Python diseñado para ejecutarse en la Raspberry Pi 5 (AArch64) y
validable en PC mediante el modo --dry-run / --once.

Implementa la arquitectura híbrida en cascada (Sección 2.5.3 y 5.5 de la tesis):
1. Monitorea el canal de telemetría EVE JSON de Suricata (/var/log/suricata/eve.json).
2. Registra los flow_id que ya dispararon alertas deterministas en Capa 2 (Suricata)
   para no reevaluar amenazas ya neutralizadas.
3. Para cada flujo "aparentemente limpio" (event_type == "flow"), extrae las métricas
   de flujo y contadores de ventana deslizante, aplica el mismo preprocesador entrenado
   (RobustScaler + One-Hot) y ejecuta inferencia en ONNX Runtime (itd_random_forest.onnx).
4. Si P(ataque) >= tau* (0.575), registra una alerta estructurada de Día Cero y aplica
   contención dinámica a nivel de kernel (iptables -I FORWARD -s <IP> -j DROP).
"""

from collections import deque
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import subprocess
import sys
import time

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = REPO_ROOT / "models" / "itd_random_forest.onnx"
DEFAULT_META_PATH = REPO_ROOT / "models" / "model_metadata.json"
DEFAULT_PREP_PATH = REPO_ROOT / "data" / "processed" / "preprocessor.joblib"
DEFAULT_ALERTS_LOG = REPO_ROOT / "results" / "metrics" / "04_itd_dryrun_alerts.jsonl"

# Mismas categorías permitidas que en ml_pipeline/02_preprocess_and_select.py
TOP_CATEGORIES = {
    "proto": {"tcp", "udp", "unas", "arp", "ospf", "sctp", "icmp"},
    "service": {"-", "dns", "http", "smtp", "ftp-data", "ftp", "ssh", "pop3", "ssl"},
    "state": {"FIN", "INT", "CON", "REQ", "RST"},
}

EDGE_NUMERIC_CANDIDATES = [
    "dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sttl", "dttl",
    "sload", "dload", "sinpkt", "dinpkt", "tcprtt", "synack", "ackdat",
    "smean", "dmean", "trans_depth", "response_body_len", "ct_srv_src",
    "ct_state_ttl", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
    "ct_dst_src_ltm", "ct_flw_http_mthd", "ct_src_ltm", "ct_srv_dst",
    "is_sm_ips_ports",
]
EDGE_CATEGORICAL_CANDIDATES = ["proto", "service", "state"]

# Mapeo de estados de flujo de Suricata a convenciones UNSW-NB15
SURICATA_STATE_MAP = {
    "closed": "FIN",
    "established": "CON",
    "new": "INT",
    "bypassed": "CON",
    "reset": "RST",
}


class FlowWindowTracker:
    """Mantiene una ventana deslizante de los últimos 100 flujos para métricas ct_*."""

    def __init__(self, maxlen: int = 100):
        self.window = deque(maxlen=maxlen)

    def update_and_count(self, src_ip: str, dst_ip: str, src_port: int, dst_port: int, service: str) -> dict:
        entry = (src_ip, dst_ip, src_port, dst_port, service)
        self.window.append(entry)
        return {
            "ct_srv_src": sum(1 for s, _, _, _, sv in self.window if s == src_ip and sv == service),
            "ct_srv_dst": sum(1 for _, d, _, _, sv in self.window if d == dst_ip and sv == service),
            "ct_dst_ltm": sum(1 for _, d, _, _, _ in self.window if d == dst_ip),
            "ct_src_ltm": sum(1 for s, _, _, _, _ in self.window if s == src_ip),
            "ct_src_dport_ltm": sum(1 for s, _, _, dp, _ in self.window if s == src_ip and dp == dst_port),
            "ct_dst_sport_ltm": sum(1 for _, d, sp, _, _ in self.window if d == dst_ip and sp == src_port),
            "ct_dst_src_ltm": sum(1 for s, d, _, _, _ in self.window if s == src_ip and d == dst_ip),
        }


def _parse_iso_duration(start_str: str | None, end_str: str | None) -> float:
    if not start_str or not end_str:
        return 0.0
    try:
        t0 = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
        return max(0.0, (t1 - t0).total_seconds())
    except ValueError:
        return 0.0


def extract_flow_features(event: dict, tracker: FlowWindowTracker) -> dict:
    """
    Extrae el diccionario de características UNSW-NB15 desde un evento Suricata EVE JSON
    de tipo 'flow'. Si el evento incluye telemetría extendida (campo opcional 'itd_meta'),
    la integra de forma transparente.
    """
    flow = event.get("flow", {})
    meta = event.get("itd_meta", {})

    src_ip = str(event.get("src_ip", "0.0.0.0"))
    dst_ip = str(event.get("dest_ip", "0.0.0.0"))
    src_port = int(event.get("src_port", 0) or 0)
    dst_port = int(event.get("dest_port", 0) or 0)

    proto = str(event.get("proto", "tcp")).strip().lower()
    service = str(event.get("app_proto", "-") or "-").strip().lower()
    if service in ("failed", "none", "unknown", ""):
        service = "-"
    if service == "tls":
        service = "ssl"

    raw_state = str(flow.get("state", "CON")).strip()
    state = SURICATA_STATE_MAP.get(raw_state.lower(), raw_state.upper())

    spkts = float(flow.get("pkts_toserver", 0) or 0)
    dpkts = float(flow.get("pkts_toclient", 0) or 0)
    sbytes = float(flow.get("bytes_toserver", 0) or 0)
    dbytes = float(flow.get("bytes_toclient", 0) or 0)

    dur = float(meta.get("dur", _parse_iso_duration(flow.get("start"), flow.get("end"))))
    safe_dur = dur if dur > 1e-6 else 1e-6

    rate = float(meta.get("rate", (spkts + dpkts) / safe_dur))
    sload = float(meta.get("sload", (sbytes * 8.0) / safe_dur))
    dload = float(meta.get("dload", (dbytes * 8.0) / safe_dur))
    smean = float(meta.get("smean", sbytes / spkts if spkts > 0 else 0.0))
    dmean = float(meta.get("dmean", dbytes / dpkts if dpkts > 0 else 0.0))
    sinpkt = float(meta.get("sinpkt", (dur * 1000.0) / spkts if spkts > 0 else 0.0))
    dinpkt = float(meta.get("dinpkt", (dur * 1000.0) / dpkts if dpkts > 0 else 0.0))

    win_counts = tracker.update_and_count(src_ip, dst_ip, src_port, dst_port, service)

    record = {
        "dur": dur,
        "spkts": spkts,
        "dpkts": dpkts,
        "sbytes": sbytes,
        "dbytes": dbytes,
        "rate": rate,
        "sttl": float(meta.get("sttl", 64.0)),
        "dttl": float(meta.get("dttl", 64.0 if dpkts > 0 else 0.0)),
        "sload": sload,
        "dload": dload,
        "sinpkt": sinpkt,
        "dinpkt": dinpkt,
        "tcprtt": float(meta.get("tcprtt", 0.0)),
        "synack": float(meta.get("synack", 0.0)),
        "ackdat": float(meta.get("ackdat", 0.0)),
        "smean": smean,
        "dmean": dmean,
        "trans_depth": float(meta.get("trans_depth", 0.0)),
        "response_body_len": float(meta.get("response_body_len", 0.0)),
        "ct_srv_src": float(meta.get("ct_srv_src", win_counts["ct_srv_src"])),
        "ct_state_ttl": float(meta.get("ct_state_ttl", 0.0)),
        "ct_dst_ltm": float(meta.get("ct_dst_ltm", win_counts["ct_dst_ltm"])),
        "ct_src_dport_ltm": float(meta.get("ct_src_dport_ltm", win_counts["ct_src_dport_ltm"])),
        "ct_dst_sport_ltm": float(meta.get("ct_dst_sport_ltm", win_counts["ct_dst_sport_ltm"])),
        "ct_dst_src_ltm": float(meta.get("ct_dst_src_ltm", win_counts["ct_dst_src_ltm"])),
        "ct_flw_http_mthd": float(meta.get("ct_flw_http_mthd", 0.0)),
        "ct_src_ltm": float(meta.get("ct_src_ltm", win_counts["ct_src_ltm"])),
        "ct_srv_dst": float(meta.get("ct_srv_dst", win_counts["ct_srv_dst"])),
        "is_sm_ips_ports": float(1.0 if (src_ip == dst_ip and src_port == dst_port) else 0.0),
        "proto": proto if proto in TOP_CATEGORIES["proto"] else "other",
        "service": service if service in TOP_CATEGORIES["service"] else "other",
        "state": state if state in TOP_CATEGORIES["state"] else "other",
    }
    return record


class ITDDaemon:
    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
        prep_path: Path,
        alerts_log: Path,
        dry_run: bool = True,
        whitelist: set[str] | None = None,
    ):
        with open(meta_path, "r", encoding="utf-8") as f:
            self.meta = json.load(f)

        self.threshold = float(self.meta["threshold_tau"])
        self.selected_indices = list(self.meta["selected_indices"])
        self.input_name = str(self.meta["input_name"])
        self.preprocessor = joblib.load(prep_path)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

        self.tracker = FlowWindowTracker(maxlen=100)
        self.suricata_alerted_flows: set[int] = set()
        self.blocked_ips: set[str] = set()
        self.whitelist = whitelist or {"127.0.0.1", "0.0.0.0"}
        self.dry_run = dry_run
        self.alerts_log = alerts_log
        self.alerts_log.parent.mkdir(parents=True, exist_ok=True)

        self.stats = {
            "events_read": 0,
            "layer2_suricata_alerts": 0,
            "flows_skipped_already_blocked_l2": 0,
            "flows_evaluated_l3": 0,
            "l3_benign": 0,
            "l3_attacks_detected": 0,
            "ips_blocked_commands": 0,
            "inference_latencies_ms": [],
        }

    def _apply_containment(self, src_ip: str) -> str:
        if src_ip in self.whitelist:
            return f"SKIPPED_WHITELIST ({src_ip})"
        if src_ip in self.blocked_ips:
            return f"ALREADY_BLOCKED ({src_ip})"

        cmd = ["sudo", "iptables", "-I", "FORWARD", "-s", src_ip, "-j", "DROP"]
        self.blocked_ips.add(src_ip)
        self.stats["ips_blocked_commands"] += 1

        if self.dry_run:
            return f"DRY_RUN: {' '.join(cmd)}"

        subprocess.run(cmd, check=False, capture_output=True, text=True)
        return f"EXECUTED: {' '.join(cmd)}"

    def process_event(self, event: dict) -> dict | None:
        self.stats["events_read"] += 1
        ev_type = event.get("event_type")
        flow_id = event.get("flow_id")

        # Capa 2: Suricata ya detectó una firma conocida
        if ev_type == "alert":
            self.stats["layer2_suricata_alerts"] += 1
            if flow_id is not None:
                self.suricata_alerted_flows.add(flow_id)
            return None

        if ev_type != "flow":
            return None

        # Arquitectura híbrida en cascada: omitir flujos ya detectados por Capa 2
        if flow_id is not None and flow_id in self.suricata_alerted_flows:
            self.stats["flows_skipped_already_blocked_l2"] += 1
            return None

        features = extract_flow_features(event, self.tracker)
        df_row = pd.DataFrame([features], columns=EDGE_NUMERIC_CANDIDATES + EDGE_CATEGORICAL_CANDIDATES)
        vec_full = self.preprocessor.transform(df_row)
        vec_sel = vec_full[:, self.selected_indices].astype(np.float32)

        t0 = time.perf_counter()
        outputs = self.session.run(None, {self.input_name: vec_sel})
        lat_ms = (time.perf_counter() - t0) * 1000.0

        prob_attack = float(outputs[1][0, 1])
        is_attack = prob_attack >= self.threshold

        self.stats["flows_evaluated_l3"] += 1
        self.stats["inference_latencies_ms"].append(lat_ms)

        src_ip = str(event.get("src_ip", "0.0.0.0"))
        dst_ip = str(event.get("dest_ip", "0.0.0.0"))

        if not is_attack:
            self.stats["l3_benign"] += 1
            return {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "flow_id": flow_id,
                "src_ip": src_ip,
                "dest_ip": dst_ip,
                "verdict": "BENIGN",
                "prob_attack": round(prob_attack, 4),
                "latency_ms": round(lat_ms, 4),
            }

        self.stats["l3_attacks_detected"] += 1
        action = self._apply_containment(src_ip)
        alert = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "flow_id": flow_id,
            "src_ip": src_ip,
            "dest_ip": dst_ip,
            "proto": event.get("proto"),
            "verdict": "ANOMALY_ZERO_DAY",
            "prob_attack": round(prob_attack, 4),
            "threshold_tau": self.threshold,
            "latency_ms": round(lat_ms, 4),
            "action": action,
        }
        with open(self.alerts_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(alert, ensure_ascii=False) + "\n")
        return alert

    def run_once(self, eve_path: Path) -> None:
        # Limpiar log previo en ejecuciones --once para reproducibilidad
        if self.alerts_log.exists():
            self.alerts_log.unlink()

        with open(eve_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                event = json.loads(line)
                res = self.process_event(event)
                if res:
                    tag = "[ALERTA-L3]" if res["verdict"] != "BENIGN" else "[LIMPIO-L3]"
                    extra = f" | {res['action']}" if "action" in res else ""
                    print(
                        f"{tag} flow={res['flow_id']} {res['src_ip']} -> {res['dest_ip']} "
                        f"| P(ataque)={res['prob_attack']:.4f} | {res['latency_ms']:.3f} ms{extra}"
                    )

    def run_follow(self, eve_path: Path, poll_interval: float = 0.05) -> None:
        print(f"[ITD] Monitoreando en tiempo real: {eve_path} (dry_run={self.dry_run}, tau={self.threshold})")
        with open(eve_path, "r", encoding="utf-8") as f:
            f.seek(0, 2)
            while True:
                line = f.readline()
                if not line:
                    time.sleep(poll_interval)
                    continue
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                    res = self.process_event(event)
                    if res and res["verdict"] != "BENIGN":
                        print(
                            f"[ALERTA-L3] {res['src_ip']} -> {res['dest_ip']} "
                            f"| P={res['prob_attack']:.4f} | {res['latency_ms']:.3f} ms | {res['action']}"
                        )
                except json.JSONDecodeError:
                    continue


def main() -> int:
    parser = argparse.ArgumentParser(description="Módulo ITD (Capa 3) — Gateway Zero Trust con ONNX Runtime")
    parser.add_argument("--eve", type=Path, default=Path("/var/log/suricata/eve.json"), help="Ruta al archivo eve.json de Suricata")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Ruta al modelo .onnx")
    parser.add_argument("--meta", type=Path, default=DEFAULT_META_PATH, help="Ruta a model_metadata.json")
    parser.add_argument("--prep", type=Path, default=DEFAULT_PREP_PATH, help="Ruta a preprocessor.joblib")
    parser.add_argument("--alerts-log", type=Path, default=DEFAULT_ALERTS_LOG, help="Archivo JSONL de alertas ITD")
    parser.add_argument("--once", action="store_true", help="Procesa el archivo completo una vez y termina (modo prueba)")
    parser.add_argument("--dry-run", action="store_true", help="Simula los comandos iptables sin modificar el kernel")
    args = parser.parse_args()

    if not args.eve.exists():
        print(f"[ERROR] No existe el archivo EVE JSON: {args.eve}")
        return 1

    daemon = ITDDaemon(
        model_path=args.model,
        meta_path=args.meta,
        prep_path=args.prep,
        alerts_log=args.alerts_log,
        dry_run=args.dry_run,
    )

    if args.once:
        daemon.run_once(args.eve)
        lats = daemon.stats["inference_latencies_ms"]
        avg_lat = float(np.mean(lats)) if lats else 0.0
        print("\n=== RESUMEN EJECUCIÓN MÓDULO ITD ===")
        print(f"Eventos leídos (eve.json)          : {daemon.stats['events_read']}")
        print(f"Alertas Capa 2 (Suricata firmas)   : {daemon.stats['layer2_suricata_alerts']}")
        print(f"Flujos omitidos (ya cubiertos L2)  : {daemon.stats['flows_skipped_already_blocked_l2']}")
        print(f"Flujos evaluados por Capa 3 (ONNX) : {daemon.stats['flows_evaluated_l3']}")
        print(f"  - Clasificados Benignos          : {daemon.stats['l3_benign']}")
        print(f"  - Alertas Día Cero / Anomalía    : {daemon.stats['l3_attacks_detected']}")
        print(f"Comandos iptables generados        : {daemon.stats['ips_blocked_commands']} (dry_run={args.dry_run})")
        print(f"Latencia promedio inferencia ONNX  : {avg_lat:.4f} ms")
    else:
        try:
            daemon.run_follow(args.eve)
        except KeyboardInterrupt:
            print("\n[ITD] Servicio detenido por el usuario.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
