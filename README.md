# CrossSafe — Surveillance intelligente des passages piétons

Projet académique de Computer Vision visant à analyser les flux vidéo d'une caméra fixe orientée vers un passage piéton afin de détecter les piétons et les véhicules, suivre leurs déplacements, analyser leurs interactions temporelles et signaler les situations potentiellement dangereuses.

> **Note importante :** CrossSafe est un outil d'aide à la surveillance. Une alerte correspond à une situation potentiellement dangereuse à examiner, jamais à une preuve juridique d'infraction.

## Structure du projet

- `configs/` : fichiers de configuration YAML (`app.yaml`, `detection.yaml`, `camera_01.yaml`)
- `data/` : vidéos d'entrée, échantillons et annotations (`videos/`, `samples/`, `annotations/`)
- `models/` : poids des modèles YOLO (ex. `yolov8n.pt`)
- `outputs/` : vidéos annotées, preuves d'événements et rapports (`annotated/`, `events/`, `reports/`)
- `src/crosssafe/` : code source modulaire du pipeline
- `scripts/` : scripts CLI (`system_check.py`, `inspect_video.py`, `run_video.py`, `export_report.py`)
- `tests/` : tests unitaires (`pytest`)

## Vérification de l'environnement (Phase 0)

```powershell
.\.venv\Scripts\Activate.ps1
python scripts/system_check.py
```
