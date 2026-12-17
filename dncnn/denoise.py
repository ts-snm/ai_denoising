#!/usr/bin/env python3
"""
Entrauscht Graustufen- oder Farbbilder mithilfe des vortrainierten DnCNN-Modells
(Zhang et al., 2017 - Residual Learning of Deep CNN for Image Denoising).
Erhaelt automatisch den Farbmodus (8-Bit Graustufen 'L' bzw. 24-Bit 'RGB').
"""

import argparse
import os
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
import torch

CURRENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CURRENT_DIR))

from dncnn import load_dncnn_model

DEFAULT_MODEL = CURRENT_DIR / "models" / "dncnn_25.pth"
SUPPORTED_EXTENSIONS = {".bmp", ".png", ".tif", ".tiff", ".jpg", ".jpeg"}


def collect_image_files(input_dir: Path) -> list[Path]:
    """Sammelt unterstuetzte Bilddateien im Eingabeverzeichnis, sortiert nach Dateiname."""
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def denoise_image(image_path: Path, model: torch.nn.Module, device: str = "cpu") -> Image.Image:
    """Entrauscht ein einzelnes Bild mit DnCNN unter Beibehaltung von RGB bzw. Graustufen."""
    with Image.open(image_path) as img:
        is_color = img.mode in ("RGB", "RGBA", "P") and img.mode not in ("L", "1")
        if is_color:
            arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
            # Alle 3 Kanaele als Batch (3, 1, H, W) in einem Forward-Pass verarbeiten
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(1).to(device)
            with torch.inference_mode():
                out_tensor = model(tensor).squeeze(1).clamp(0.0, 1.0).permute(1, 2, 0).cpu().numpy()
            out_uint8 = (out_tensor * 255.0).round().astype(np.uint8)
            return Image.fromarray(out_uint8, mode="RGB")

        arr = np.array(img.convert("L"), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).to(device)
        with torch.inference_mode():
            out_tensor = model(tensor)
        out_arr = out_tensor.squeeze().clamp(0.0, 1.0).cpu().numpy()
        out_uint8 = (out_arr * 255.0).round().astype(np.uint8)
        return Image.fromarray(out_uint8, mode="L")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bilder mit DnCNN entrauschen.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Eingabeverzeichnis mit Bildern")
    parser.add_argument("--output-dir", type=Path, required=True, help="Ausgabeverzeichnis fuer entrauschte Bilder")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Pfad zur .pth-Gewichtsdatei")
    parser.add_argument("--format", choices=["bmp", "png", "tiff"], default="bmp", help="Ausgabeformat (Standard: bmp)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="Inferenz-Device (cpu/cuda)")
    parser.add_argument("--overwrite", action="store_true", help="Bereits vorhandene Ausgabedateien ueberschreiben")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        print(f"Fehler: Eingabeordner '{args.input_dir}' existiert nicht.", file=sys.stderr)
        sys.exit(1)

    if not args.model.is_file():
        print(f"Fehler: Modelldatei '{args.model}' nicht gefunden.", file=sys.stderr)
        sys.exit(1)

    files = collect_image_files(args.input_dir)
    if not files:
        print(f"Keine passenden Bilder in '{args.input_dir}' gefunden.", file=sys.stderr)
        sys.exit(1)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Lade DnCNN-Modell aus: {args.model}...")
    model = load_dncnn_model(args.model, device=args.device)
    print(f"Modell ({model.nb} Layer) erfolgreich auf '{args.device}' geladen.")
    print(f"Entrausche {len(files)} Bilder nach '{args.output_dir}' (Format: .{args.format})...\n", flush=True)

    t_start = time.time()
    processed = 0
    for idx, file_path in enumerate(files, start=1):
        out_filename = f"{file_path.stem}.{args.format}"
        out_path = args.output_dir / out_filename
        if not args.overwrite and out_path.exists() and out_path.stat().st_size > 0:
            continue

        t0 = time.time()
        denoised_img = denoise_image(file_path, model, device=args.device)
        tmp_path = out_path.with_suffix(".tmp")
        denoised_img.save(tmp_path, format=args.format.upper())
        os.replace(tmp_path, out_path)
        processed += 1
        dt = time.time() - t0
        if idx % 10 == 0 or idx == len(files) or idx == 1:
            print(f"  [{idx:3d}/{len(files)}] {file_path.name} -> {out_filename} ({dt:.2f} s/Bild)", flush=True)

    total_time = time.time() - t_start
    print(f"\nFertig! {processed} Bilder neu verarbeitet ({len(files)} gesamt) in {total_time:.1f} s.")
    print(f"Entrauschte Bilder liegen in: {args.output_dir}")


if __name__ == "__main__":
    main()
