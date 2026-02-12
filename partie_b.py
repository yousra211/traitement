"""
=============================================================================
Partie B : Simulation IoT et Détection d'Anomalies (Crues)
=============================================================================
Ce script simule un capteur IoT qui :
  1. Lit séquentiellement les images du dossier test/ (flux IoT).
  2. Utilise le modèle U-Net entraîné (Partie A) pour prédire le masque eau.
  3. Calcule le taux d'occupation de l'eau (% de pixels « eau »).
  4. Compare ce taux à un seuil pour qualifier l'état : Normal / Inondation.
  5. Enregistre les résultats dans un fichier JSON (historique capteur).

Technologies : Python, TensorFlow / Keras, OpenCV, NumPy
=============================================================================
"""

import os
import json
import time
import datetime
import numpy as np
import cv2
import tensorflow as tf

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TEST_IMG_DIR = os.path.join(BASE_DIR, "riwa_v2", "test", "images")
TEST_MASK_DIR = os.path.join(BASE_DIR, "riwa_v2", "test", "masks")
MODEL_PATH = os.path.join(BASE_DIR, "water_unet_model.keras")
OUTPUT_JSON = os.path.join(BASE_DIR, "iot_sensor_log.json")

IMG_HEIGHT = 128
IMG_WIDTH = 128
FLOOD_THRESHOLD = 50.0  # seuil d'alerte en pourcentage (%)
SENSOR_ID = "RIWA-CAM-001"
SIMULATION_DELAY = 0.3  # délai entre chaque « capture » (secondes)

# ---------------------------------------------------------------------------
# 2. Fonctions utilitaires
# ---------------------------------------------------------------------------

def load_model():
    """Charge le modèle U-Net sauvegardé."""
    from partie_a_unet import dice_coefficient, iou_metric
    print(f"[IOT] Chargement du modèle depuis {MODEL_PATH} …")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "dice_coefficient": dice_coefficient,
            "iou_metric": iou_metric,
        },
    )
    print("[IOT] Modèle chargé avec succès.")
    return model


def preprocess_image(img_path: str) -> np.ndarray:
    """Charge et prétraite une image pour le modèle."""
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (IMG_WIDTH, IMG_HEIGHT))
    img_normalized = img_resized.astype(np.float32) / 255.0
    return img_normalized


def predict_mask(model, image: np.ndarray) -> np.ndarray:
    """Prédit le masque binaire à partir d'une image prétraitée."""
    input_tensor = np.expand_dims(image, axis=0)
    prediction = model.predict(input_tensor, verbose=0)
    mask = (prediction[0, :, :, 0] > 0.5).astype(np.uint8)
    return mask


def compute_water_ratio(mask: np.ndarray) -> float:
    """Calcule le taux d'occupation de l'eau (% de pixels = 1)."""
    total_pixels = mask.shape[0] * mask.shape[1]
    water_pixels = int(np.sum(mask))
    return (water_pixels / total_pixels) * 100.0


def load_ground_truth_mask(img_fname: str) -> np.ndarray | None:
    """Charge le masque de vérité terrain s'il existe."""
    mask_fname = os.path.splitext(img_fname)[0] + ".png"
    mask_path = os.path.join(TEST_MASK_DIR, mask_fname)
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
        return (mask > 127).astype(np.uint8)
    return None


def classify_status(water_ratio: float) -> str:
    """Classifie l'état en fonction du seuil."""
    return "INONDATION" if water_ratio >= FLOOD_THRESHOLD else "NORMAL"

# ---------------------------------------------------------------------------
# 3. Simulation du capteur IoT
# ---------------------------------------------------------------------------

def simulate_iot_stream(model):
    """
    Simule un flux IoT : parcourt les images test séquentiellement,
    réalise l'inférence, logue les résultats.
    """
    image_files = sorted([
        f for f in os.listdir(TEST_IMG_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

    if not image_files:
        print(f"[ERREUR] Aucune image trouvée dans {TEST_IMG_DIR}")
        return []

    print(f"[IOT] Démarrage de la simulation – {len(image_files)} images à traiter")
    print(f"[IOT] Seuil d'alerte : {FLOOD_THRESHOLD}%")
    print("-" * 70)

    sensor_log = []
    previous_ratio = None

    for idx, fname in enumerate(image_files, start=1):
        img_path = os.path.join(TEST_IMG_DIR, fname)
        timestamp = datetime.datetime.now().isoformat()

        # Prétraitement et prédiction
        image = preprocess_image(img_path)
        pred_mask = predict_mask(model, image)
        water_ratio = compute_water_ratio(pred_mask)

        # Variation par rapport à la mesure précédente
        variation = 0.0 if previous_ratio is None else water_ratio - previous_ratio
        previous_ratio = water_ratio

        # Classification
        status = classify_status(water_ratio)

        # Comparaison avec la vérité terrain (si disponible)
        gt_mask = load_ground_truth_mask(fname)
        gt_ratio = None
        if gt_mask is not None:
            gt_ratio = compute_water_ratio(gt_mask)

        # Enregistrement
        record = {
            "sensor_id": SENSOR_ID,
            "timestamp": timestamp,
            "image": fname,
            "water_ratio_percent": round(water_ratio, 2),
            "variation_percent": round(variation, 2),
            "status": status,
            "threshold": FLOOD_THRESHOLD,
            "ground_truth_ratio": round(gt_ratio, 2) if gt_ratio is not None else None,
        }
        sensor_log.append(record)

        # Affichage console
        alert_marker = " ⚠️  ALERTE" if status == "INONDATION" else ""
        gt_info = f" (GT: {gt_ratio:.1f}%)" if gt_ratio is not None else ""
        print(
            f"  [{idx:03d}/{len(image_files)}] {fname:40s} | "
            f"Eau: {water_ratio:5.1f}% | Δ: {variation:+5.1f}% | "
            f"{status:11s}{gt_info}{alert_marker}"
        )

        time.sleep(SIMULATION_DELAY)

    print("-" * 70)

    # Statistiques globales
    ratios = [r["water_ratio_percent"] for r in sensor_log]
    alerts = [r for r in sensor_log if r["status"] == "INONDATION"]
    print(f"[IOT] Simulation terminée.")
    print(f"  Images traitées : {len(sensor_log)}")
    print(f"  Taux d'eau moyen : {np.mean(ratios):.1f}%")
    print(f"  Taux d'eau max   : {np.max(ratios):.1f}%")
    print(f"  Alertes inondation : {len(alerts)} / {len(sensor_log)}")

    return sensor_log

# ---------------------------------------------------------------------------
# 4. Sauvegarde du journal
# ---------------------------------------------------------------------------

def save_log(sensor_log: list):
    """Sauvegarde le journal du capteur dans un fichier JSON."""
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(sensor_log, f, indent=2, ensure_ascii=False)
    print(f"[IOT] Journal sauvegardé : {OUTPUT_JSON}")

# ---------------------------------------------------------------------------
# 5. Point d'entrée
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("PARTIE B – Simulation IoT & Détection d'anomalies")
    print("=" * 60)

    model = load_model()
    sensor_log = simulate_iot_stream(model)
    save_log(sensor_log)
    return sensor_log


if __name__ == "__main__":
    main()
