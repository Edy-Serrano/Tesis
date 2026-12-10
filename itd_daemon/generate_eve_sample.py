"""
Genera un archivo itd_daemon/eve_sample.json realista en formato Suricata EVE JSON
tomando flujos reales del conjunto de prueba UNSW-NB15 (benignos y de múltiples
familias de ataque), incluyendo 1 alerta previa de Capa 2 (Suricata) para validar
la lógica híbrida en cascada en modo --dry-run en PC.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json
import sys

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_TEST_CSV = REPO_ROOT / "data" / "raw" / "UNSW_NB15_testing-set.csv"
OUT_EVE_PATH = REPO_ROOT / "itd_daemon" / "eve_sample.json"


def row_to_eve_flow(row: pd.Series, flow_id: int, idx: int, base_time: datetime) -> dict:
    dur = float(row["dur"])
    t_start = base_time + timedelta(seconds=idx * 2)
    t_end = t_start + timedelta(seconds=max(dur, 0.001))

    is_attack = int(row["label"]) == 1
    src_ip = f"192.168.50.{100 + idx}" if is_attack else f"192.168.50.{10 + idx}"
    dst_ip = "203.0.113.45" if is_attack else "142.250.190.78"

    return {
        "timestamp": t_end.isoformat(),
        "flow_id": flow_id,
        "event_type": "flow",
        "src_ip": src_ip,
        "src_port": 49152 + idx,
        "dest_ip": dst_ip,
        "dest_port": 443 if str(row["service"]) in ("-", "ssl", "http") else 53,
        "proto": str(row["proto"]).upper(),
        "app_proto": "tls" if str(row["service"]) == "ssl" else str(row["service"]),
        "flow": {
            "pkts_toserver": int(row["spkts"]),
            "pkts_toclient": int(row["dpkts"]),
            "bytes_toserver": int(row["sbytes"]),
            "bytes_toclient": int(row["dbytes"]),
            "start": t_start.isoformat(),
            "end": t_end.isoformat(),
            "state": str(row["state"]),
        },
        "itd_meta": {
            "dur": float(row["dur"]),
            "rate": float(row["rate"]),
            "sttl": float(row["sttl"]),
            "dttl": float(row["dttl"]),
            "sload": float(row["sload"]),
            "dload": float(row["dload"]),
            "sinpkt": float(row["sinpkt"]),
            "dinpkt": float(row["dinpkt"]),
            "tcprtt": float(row["tcprtt"]),
            "synack": float(row["synack"]),
            "ackdat": float(row["ackdat"]),
            "smean": float(row["smean"]),
            "dmean": float(row["dmean"]),
            "trans_depth": float(row["trans_depth"]),
            "response_body_len": float(row["response_body_len"]),
            "ct_srv_src": float(row["ct_srv_src"]),
            "ct_state_ttl": float(row["ct_state_ttl"]),
            "ct_dst_ltm": float(row["ct_dst_ltm"]),
            "ct_src_dport_ltm": float(row["ct_src_dport_ltm"]),
            "ct_dst_sport_ltm": float(row["ct_dst_sport_ltm"]),
            "ct_dst_src_ltm": float(row["ct_dst_src_ltm"]),
            "ct_flw_http_mthd": float(row["ct_flw_http_mthd"]),
            "ct_src_ltm": float(row["ct_src_ltm"]),
            "ct_srv_dst": float(row["ct_srv_dst"]),
        },
        "_ground_truth": {"label": int(row["label"]), "attack_cat": str(row["attack_cat"])},
    }


def main() -> int:
    if not RAW_TEST_CSV.exists():
        print(f"[ERROR] No existe {RAW_TEST_CSV}. Ejecuta primero 01_download_dataset.py.")
        return 1

    df = pd.read_csv(RAW_TEST_CSV)
    base_time = datetime(2026, 12, 9, 22, 0, 0, tzinfo=timezone.utc)

    # Seleccionar 7 flujos benignos y 8 flujos maliciosos representativos (1 cubierto por Capa 2)
    benign_rows = df[df["attack_cat"] == "Normal"].sample(7, random_state=42)
    attack_cats = ["Exploits", "DoS", "Reconnaissance", "Backdoor", "Generic", "Shellcode", "Worms", "Analysis"]
    attack_rows = pd.concat(
        [df[df["attack_cat"] == cat].sample(1, random_state=42) for cat in attack_cats],
        ignore_index=True,
    )

    events = []
    flow_id_base = 100001

    # 1) Simular 1 alerta de firma Suricata (Capa 2) sobre el primer ataque (Exploits)
    first_attack_flow_id = flow_id_base + 7
    events.append(
        {
            "timestamp": (base_time + timedelta(seconds=14)).isoformat(),
            "flow_id": first_attack_flow_id,
            "event_type": "alert",
            "src_ip": "192.168.50.107",
            "src_port": 49159,
            "dest_ip": "203.0.113.45",
            "dest_port": 443,
            "proto": "TCP",
            "alert": {
                "action": "allowed",
                "signature_id": 2024897,
                "signature": "ET EXPLOIT Known Malicious Payload (Capa 2 Firma)",
                "category": "Attempted Administrator Privilege Gain",
                "severity": 1,
            },
        }
    )

    # 2) Agregar 7 flujos benignos
    for i, (_, row) in enumerate(benign_rows.iterrows()):
        events.append(row_to_eve_flow(row, flow_id_base + i, i, base_time))

    # 3) Agregar 8 flujos maliciosos (el primero tiene alerta L2; los otros 7 simulan evasión de firmas)
    for j, (_, row) in enumerate(attack_rows.iterrows()):
        idx = 7 + j
        events.append(row_to_eve_flow(row, flow_id_base + idx, idx, base_time))

    OUT_EVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_EVE_PATH, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    print(f"[OK] Generado {OUT_EVE_PATH} con {len(events)} eventos (1 alerta L2 + 7 benignos + 8 ataques).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
