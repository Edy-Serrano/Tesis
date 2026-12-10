"""
Paso 4 (Parte 1): Descarga automatizada del dataset UNSW-NB15.

Descarga los archivos oficiales de entrenamiento y prueba:
- UNSW_NB15_training-set.csv
- UNSW_NB15_testing-set.csv

Guarda los archivos en data/raw/ (excluidos de Git mediante .gitignore).
"""

from pathlib import Path
import sys
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"

FILES = {
    "UNSW_NB15_training-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_training-set.csv",
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_training-set.csv",
    ],
    "UNSW_NB15_testing-set.csv": [
        "https://huggingface.co/datasets/Mouwiya/UNSW-NB15/resolve/main/UNSW_NB15_testing-set.csv",
        "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/UNSW_NB15_testing-set.csv",
    ],
}


def download_file(filename: str, urls: list[str], dest_dir: Path) -> Path:
    dest_path = dest_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        print(f"[OK] {filename} ya existe ({dest_path.stat().st_size / 1e6:.2f} MB).")
        return dest_path

    for url in urls:
        print(f"[DESC] Intentando descargar {filename} desde:\n       {url}")
        try:
            with requests.get(url, stream=True, timeout=60, allow_redirects=True) as r:
                r.raise_for_status()
                tmp_path = dest_path.with_suffix(".tmp")
                total = 0
                with open(tmp_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
                            total += len(chunk)
                if total < 1_000_000:
                    tmp_path.unlink(missing_ok=True)
                    raise ValueError(f"Archivo demasiado pequeño ({total} bytes), posible error HTML.")
                tmp_path.replace(dest_path)
                print(f"[OK] {filename} descargado ({total / 1e6:.2f} MB).")
                return dest_path
        except Exception as exc:
            print(f"[WARN] Falló {url}: {exc}")

    raise RuntimeError(f"No se pudo descargar {filename} desde ninguna fuente.")


def main() -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for filename, urls in FILES.items():
        download_file(filename, urls, RAW_DIR)
    print("\n[LISTO] Dataset UNSW-NB15 disponible en:", RAW_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
