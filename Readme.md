# 🌊 Système IoT de Surveillance des Crues par Segmentation d'Images et IA Générative

## Description
Prototype logiciel de surveillance du niveau d'une rivière, détection visuelle d'inondation (anomalie) et génération automatique de rapports d'alerte via IA.

## Architecture

| Fichier | Partie | Description |
|---------|--------|-------------|
| `partie_a_unet.py` | **A – Deep Learning** | Entraînement du modèle U-Net pour la segmentation sémantique de l'eau |
| `partie_b_iot.py` | **B – Simulation IoT** | Simulation d'un capteur IoT avec détection d'anomalies |
| `partie_c_llm.py` | **C – IA Générative** | Génération d'alertes textuelles via LLM |
| `app_streamlit.py` | **Frontend** | Dashboard interactif Streamlit |

## Dataset
**RIWA v2** (River Water Segmentation Dataset) dans `riwa_v2/` :
- `images/` + `masks/` : 1142 images d'entraînement
- `validation/` : 167 images de validation
- `test/` : 323 images pour la simulation IoT

## Installation
```bash
pip install -r requirements.txt
```

## Exécution

### 1. Entraîner le modèle U-Net (Partie A)
```bash
python partie_a_unet.py
```
Produit : `water_unet_model.keras`, `training_curves.png`

### 2. Lancer la simulation IoT (Partie B)
```bash
python partie_b_iot.py
```
Produit : `iot_sensor_log.json`

### 3. Générer les alertes LLM (Partie C)
```bash
# Mode local (pas de clé API requise)
python partie_c_llm.py

# Avec OpenAI
export LLM_PROVIDER=openai
export OPENAI_API_KEY=sk-...
python partie_c_llm.py

# Avec Ollama local
export LLM_PROVIDER=ollama
python partie_c_llm.py
```
Produit : `alerts_log.json`

### 4. Lancer le dashboard Streamlit
```bash
streamlit run app_streamlit.py
```

## Technologies
- **Python** + **TensorFlow/Keras** + **OpenCV** + **NumPy**
- **Streamlit** pour le frontend
- **API LLM** (OpenAI / HuggingFace / Ollama / fallback local)
