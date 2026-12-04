# 🚦 CrossSafe — Guide d'Installation Rapide

## Prérequis

- **Python 3.11** installé ([télécharger ici](https://www.python.org/downloads/release/python-3119/))
- **Windows 10/11**
- **GPU NVIDIA** (recommandé) ou **CPU** (ça marche aussi, mais plus lent)

---

## Installation (5 minutes)

### Étape 1 : Ouvrir un terminal

Clic droit sur le dossier du projet → **"Ouvrir dans le terminal"** (ou PowerShell)

### Étape 2 : Créer l'environnement virtuel

```powershell
python -m venv .venv
```

### Étape 3 : Activer l'environnement

```powershell
.\.venv\Scripts\Activate.ps1
```

> ⚠️ Si tu as une erreur de permission, tape d'abord :
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
> ```

### Étape 4 : Installer les bibliothèques

**Si tu as un GPU NVIDIA :**
```powershell
pip install -r requirements.txt
```

**Si tu n'as PAS de GPU (CPU seulement) :**
```powershell
pip install torch==2.14.1 torchvision==0.29.1
pip install ultralytics==8.4.220 lap==0.5.14 opencv-python==5.1.0.95
pip install streamlit==1.67.0 streamlit-drawable-canvas==0.13.0 plotly==7.2.0
pip install pandas==3.1.1 PyYAML==6.0.4 python-dotenv==1.2.4
pip install imageio==2.38.2 imageio-ffmpeg==0.8.2 pytest==9.2.0
```

### Étape 5 : Vérifier que tout marche

```powershell
python scripts/system_check.py
```

Tu devrais voir :
```
✅ Python OK
✅ PyTorch OK
✅ CUDA: True (ou False si CPU)
✅ Ultralytics OK
✅ OpenCV OK
```

---

## Lancer l'application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run src/crosssafe/ui/streamlit_app.py
```

Ça ouvre automatiquement le navigateur sur `http://localhost:8501`

### Utilisation :
1. **Importer une vidéo** (bouton Upload à gauche)
2. **Définir le ROI** (cliquer sur 🎯 Définir ROI)
3. **Lancer l'analyse** (cliquer sur ▶️ Lancer l'analyse)
4. **Voir les résultats** dans les onglets : Vue Live, Événements, Statistiques, Preuves

---

## Lancer les tests

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest tests/ --ignore=tests/test_ui_smoke.py -v
```

Tu devrais voir : `26 passed`

---

## Structure du projet

```
Computer Vision/
├── src/crosssafe/          ← Code source principal
│   ├── detection/          ← Détection YOLOv8
│   ├── tracking/           ← Suivi ByteTrack
│   ├── geometry/           ← Zones ROI et calibration
│   ├── behavior/           ← États piétons/véhicules
│   ├── events/             ← Gestion des événements
│   ├── storage/            ← Base de données SQLite
│   ├── video/              ← Lecture/écriture vidéo
│   └── ui/                 ← Interface Streamlit
├── scripts/                ← Scripts utilitaires
├── configs/                ← Fichiers de configuration
├── data/videos/            ← Mettre les vidéos ici
├── outputs/                ← Résultats de l'analyse
├── tests/                  ← Tests automatisés
└── requirements.txt        ← Liste des bibliothèques
```

---

## En cas de problème

| Problème | Solution |
|----------|----------|
| `python` introuvable | Installer Python 3.11 et cocher "Add to PATH" |
| Erreur CUDA | Normal si pas de GPU → le projet utilise le CPU automatiquement |
| `pip install` très lent | PyTorch fait ~2 Go, patience ! |
| Port 8501 occupé | `streamlit run ... --server.port 8502` |
