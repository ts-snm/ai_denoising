#!/usr/bin/env python3
"""
Laedt die offiziellen vortrainierten SwinIR-Modelle (GitHub Release v0.0)
in das Unterverzeichnis swinir/models/ herunter.
"""

import argparse
import os
from pathlib import Path
import sys
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent
MODELS_DIR = REPO_ROOT / "swinir" / "models"

SWINIR_MODELS = {
    "gray": {
        "filename": "004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/004_grayDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "expected_bytes": 122879887,
        "description": "SwinIR Graustufen-Denoising (sigma=25)",
    },
    "color": {
        "filename": "005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "url": "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/005_colorDN_DFWB_s128w8_SwinIR-M_noise25.pth",
        "expected_bytes": 122905743,
        "description": "SwinIR Farbbild-Denoising (sigma=25)",
    },
}


def download_file(url: str, target_path: Path, expected_bytes: int) -> None:
    """Laedt eine Datei atomar mit Fortschrittsanzeige herunter und prueft die Groesse."""
    tmp_path = target_path.with_suffix(".pth.tmp")
    chunk_size = 1024 * 256
    downloaded = 0

    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as response, tmp_path.open("wb") as out_file:
        total_header = response.headers.get("Content-Length")
        total = int(total_header) if total_header else expected_bytes
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            out_file.write(chunk)
            downloaded += len(chunk)
            pct = (downloaded / total * 100.0) if total > 0 else 0.0
            print(
                f"\r  Fortschritt: {downloaded / (1024 * 1024):6.1f} / {total / (1024 * 1024):6.1f} MB ({pct:5.1f} %)",
                end="",
                flush=True,
            )
    print()

    actual_bytes = tmp_path.stat().st_size
    if expected_bytes > 0 and actual_bytes != expected_bytes:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Dateigroesse stimmt nicht fuer {target_path.name}: "
            f"erwartet {expected_bytes} Bytes, erhalten {actual_bytes} Bytes."
        )

    os.replace(tmp_path, target_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Vortrainierte SwinIR-Modelle herunterladen.")
    parser.add_argument(
        "--only",
        choices=["all", "gray", "color"],
        default="all",
        help="Nur bestimmtes Modell laden (Standard: all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bereits vorhandene Modelle erneut herunterladen",
    )
    args = parser.parse_args()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    keys = ["gray", "color"] if args.only == "all" else [args.only]

    for key in keys:
        spec = SWINIR_MODELS[key]
        target = MODELS_DIR / spec["filename"]
        if (
            not args.force
            and target.is_file()
            and target.stat().st_size == spec["expected_bytes"]
        ):
            print(f"[Uebersprungen] {spec['filename']} bereits vollstaendig vorhanden.")
            continue

        print(f"Lade {spec['description']}: {spec['filename']}...")
        try:
            download_file(spec["url"], target, spec["expected_bytes"])
            print(f"[OK] Gespeichert unter: {target}\n")
        except Exception as exc:
            print(f"\n[Fehler] Download fehlgeschlagen fuer {spec['filename']}: {exc}", file=sys.stderr)
            sys.exit(1)

    print("Alle gewuenschten SwinIR-Modelle sind einsatzbereit.")


if __name__ == "__main__":
    main()
