# KI-Bildentrauschungs-Tools (DnCNN, MPRNet, SwinIR)

Dieses Repository enthält drei eigenständige Python-CLI-Werkzeuge zum Entrauschen von Bildern auf Basis von PyTorch:

| Verfahren | Architektur / Paper | Modellgewichte im Repo | Ziel-Anwendungsfall |
| :--- | :--- | :--- | :--- |
| **DnCNN** | Deep CNN Residual Learning (Zhang et al., 2017) | **Ja** (`dncnn_25.pth`, `dncnn_gray_blind.pth`, ~4,7 MB) | Schnelle Entrauschung (Graustufen & RGB-kanalweise) |
| **MPRNet** | Multi-Stage Progressive Image Restoration (Zamir et al., CVPR 2021) | **Ja** (`model_denoising.pth`, ~60 MB) | Reales Kamera-/Sensorrauschen und Farbbilder |
| **SwinIR** | Image Restoration Using Swin Transformer (Liang et al., ICCV 2021) | **Per Download-Skript** (2 × ~118 MB wegen GitHub-100-MB-Limit) | Transformer-basierte Denoising-Qualität (Graustufen & Farbe) |

---

## 1. Voraussetzungen & Installation

Benötigt wird **Python ≥ 3.10** sowie die Abhängigkeiten aus `requirements.txt` (`torch`, `numpy`, `Pillow`).

```bash
git clone <REPO-URL>
cd ki_denoising_tools

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Hinweis zu PyTorch (CPU vs. GPU/CUDA):**  
> `pip install torch` installiert unter Linux standardmäßig PyTorch inkl. CUDA-Unterstützung (falls eine NVIDIA-GPU vorhanden ist). Auf Rechnern ohne GPU genügt für deutlich kleineren Download alternativ:  
> `pip install torch --index-url https://download.pytorch.org/whl/cpu`

---

## 2. SwinIR-Gewichte herunterladen (einmalig)

Die Gewichte für **DnCNN** (`dncnn/models/`) und **MPRNet** (`mprnet/models/`) sind bereits direkt im Repository enthalten.  
Da die offiziellen **SwinIR**-Gewichte jeweils ~118 MB groß sind (über dem GitHub-Dateilimit von 100 MB), werden sie über das beiliegende Skript aus dem offiziellen GitHub-Release (`JingyunLiang/SwinIR v0.0`) nachgeladen:

```bash
python3 download_swinir_models.py
```

Optionale Parameter für das Download-Skript:
- `--only gray` oder `--only color`: Nur das Graustufen- bzw. Farbmodell laden.
- `--force`: Bereits vorhandene `.pth`-Dateien erneut herunterladen.

---

## 3. Verwendung der Entrauschungstools

Alle drei Tools verarbeiten alle Bilder eines Eingabeordners (`--input-dir`) und speichern die entrauschten Bilder in den Ausgabeordner (`--output-dir`).

- **Unterstützte Eingabeformate:** `.bmp`, `.png`, `.tif`, `.tiff`, `.jpg`, `.jpeg`
- **Unterstützte Ausgabeformate (`--format`):** `bmp` (Standard), `png`, `tiff`
- **Farbmodus:** Graustufenbilder (`L`, inkl. 1-Bit `1`) werden als 8-Bit-Graustufen ausgegeben; Farbbilder als 24-Bit-RGB.
- **Fortsetzen unterbrochener Läufe:** Bereits existierende Ausgabedateien werden standardmäßig übersprungen (mit `--overwrite` werden alle neu berechnet).

### DnCNN

```bash
python3 dncnn/denoise.py \
    --input-dir /pfad/zu/verrauschten_bildern \
    --output-dir /pfad/zu/ausgabe_dncnn \
    --format bmp
```

Optionales anderes Gewicht (z. B. für variables/blindes Rauschen):

```bash
python3 dncnn/denoise.py \
    --input-dir /pfad/zu/verrauschten_bildern \
    --output-dir /pfad/zu/ausgabe_dncnn \
    --model dncnn/models/dncnn_gray_blind.pth
```

### MPRNet

```bash
python3 mprnet/denoise.py \
    --input-dir /pfad/zu/verrauschten_bildern \
    --output-dir /pfad/zu/ausgabe_mprnet \
    --format bmp
```

### SwinIR

```bash
python3 swinir/denoise.py \
    --input-dir /pfad/zu/verrauschten_bildern \
    --output-dir /pfad/zu/ausgabe_swinir \
    --format bmp
```

---

## 4. Wichtige CLI-Optionen im Überblick

| Option | Tools | Beschreibung |
| :--- | :--- | :--- |
| `--input-dir` *(Pflicht)* | Alle | Ordner mit den Eingabebildern |
| `--output-dir` *(Pflicht)* | Alle | Zielordner (wird bei Bedarf erstellt) |
| `--format` | Alle | Ausgabeformat: `bmp` (Standard), `png`, `tiff` |
| `--device` | Alle | `cuda` (falls GPU verfügbar) oder `cpu` |
| `--overwrite` | Alle | Bereits vorhandene Ausgabedateien überschreiben |
| `--model` | DnCNN, MPRNet | Abweichender Pfad zu einer `.pth`-Modelldatei |
| `--model-gray` / `--model-color` | SwinIR | Abweichende Pfade für Graustufen- bzw. Farbmodell |
| `--tile` | SwinIR | Kachelgröße in Pixeln (z. B. `--tile 256` bei großen Bildern oder knappem RAM/VRAM; `0` = Standard ohne Kachelung) |

---

## 5. Performance-Hinweise

- **DnCNN** ist auch auf der CPU sehr schnell (oft unter 1 s pro Bild).
- **MPRNet** und **SwinIR** sind deutlich rechenintensiver: Auf der CPU kann ein 512×768-Bild je nach Prozessor mehrere Sekunden bis wenige Minuten dauern; mit einer CUDA-GPU geht es um ein Vielfaches schneller (`--device cuda`).
- Bei sehr großen Bildern mit **SwinIR** hilft `--tile 256` (oder `128`), Speicherengpässe zu vermeiden.
