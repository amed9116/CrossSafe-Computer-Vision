# 🚦 CrossSafe — Surveillance Intelligente des Passages Piétons

Projet académique de **Computer Vision** visant à analyser les flux vidéo d'une caméra fixe (fichier vidéo, webcam ou flux RTSP) orientée vers un passage piéton afin de détecter les piétons et les véhicules, suivre leurs déplacements, analyser leurs interactions temporelles et signaler les situations potentiellement dangereuses.

> ⚠️ **Positionnement :** CrossSafe est un **outil d'aide à la surveillance**. Les alertes signalent des *situations potentiellement dangereuses à examiner par un opérateur*, jamais des preuves juridiques d'infraction.

---

## 📸 Aperçu de l'interface (Dashboard Streamlit)

### 1. Supervision Live & File d'alertes
![Supervision Live](docs/screenshots/01_supervision_live.jpg)

### 2. Analytique & Facteurs de risque (Plotly)
![Analytique](docs/screenshots/02_analytique.png)

### 3. Galerie des Preuves (Captures JPEG)
![Preuves](docs/screenshots/03_preuves.jpg)

### 4. Éditeur ROI & Calibration métrique (TTC)
![Éditeur ROI et Calibration TTC](docs/screenshots/04_roi_calibration.jpg)

---

## 🧠 Pipeline & Fonctionnalités Clés

1. **Détection Multi-Classes (`YOLOv8n / YOLOv8s`) :** résolutions adaptatives (`640 / 960 / 1280 px`), accélération CUDA avec repli automatique CPU.
2. **Tracking Multi-Objets (`ByteTrack`) :** identifiants persistants, gestion des occlusions (`ACTIVE → BUFFERING → LOST`) et historique des trajectoires.
3. **Géométrie ROI & Foot-Point :** zones normalisées `[0, 1]` par vidéo (`configs/cameras/`), ancrage au sol (*foot-point*) pour le passage piéton, la zone d'approche et la ligne d'arrêt.
4. **Calibration Métrique & TTC :** calibration interactive en 2 points (`pixels_per_meter`) activant le calcul du **TTC (Time-To-Collision)** en secondes, de la vitesse en **km/h** et de la distance en mètres.
5. **Moteur de Risque Explicable :** scoring pondéré (`LOW < 0.35`, `MEDIUM 0.35–0.65`, `HIGH ≥ 0.65`) avec bonus `TTC < 1.5s (+0.15)` et gestion anti-doublons (`EventManager` + SQLite + preuves JPEG).
6. **Évaluation & Rapports (Phase 8) :** export CSV/JSON, métriques système et benchmark `CUDA vs CPU`.

---

## 🚀 Installation & Lancement rapide

```powershell
# 1. Créer et activer l'environnement virtuel (Python 3.11)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Lancer le tableau de bord Streamlit
streamlit run src/crosssafe/ui/streamlit_app.py
```

### Lancer les tests automatisés (`32 / 32 passed`)
```powershell
python -m pytest tests/ -v
```
