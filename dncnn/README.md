# DnCNN Bildentrauschung

Implementiert **DnCNN** nach Kai Zhang et al. (2017): *„Beyond a Gaussian Denoiser: Residual Learning of Deep CNN for Image Denoising“*.

## Enthaltene Dateien

- `dncnn.py`: PyTorch-Netzwerkdefinition (`DnCNN`) und Modell-Loader (`load_dncnn_model`).
- `denoise.py`: CLI-Skript zur Stapelverarbeitung von Bildordnern.
- `models/`:
  - `dncnn_25.pth`: Vortrainiertes Modell für Rauschlevel $\sigma = 25$ (Standard).
  - `dncnn_gray_blind.pth`: Vortrainiertes Modell für blindes/variables Rauschen.

## Beispiel

```bash
python3 dncnn/denoise.py --input-dir ./eingabe --output-dir ./ausgabe_dncnn --format bmp
```
