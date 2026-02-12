"""
=============================================================================
Frontend Streamlit – Dashboard de Surveillance des Crues
=============================================================================
Interface web interactive pour :
  ● Visualiser le flux IoT (images + masques prédits)
  ● Afficher l'historique des mesures et les statistiques
  ● Détecter et signaler les anomalies (inondations)
  ● Générer des alertes via LLM en temps réel

Lancement :
  streamlit run app_streamlit.py

Technologies : Streamlit, TensorFlow, OpenCV, Matplotlib
=============================================================================
"""

import os
import json
import time
import datetime
import numpy as np
import cv2
import streamlit as st
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration des chemins
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RIWA_DIR = os.path.join(BASE_DIR, "riwa_v2")
TEST_IMG_DIR = os.path.join(RIWA_DIR, "test", "images")
TEST_MASK_DIR = os.path.join(RIWA_DIR, "test", "masks")
MODEL_PATH = os.path.join(BASE_DIR, "water_unet_model.keras")
IOT_LOG_PATH = os.path.join(BASE_DIR, "iot_sensor_log.json")
ALERTS_LOG_PATH = os.path.join(BASE_DIR, "alerts_log.json")

IMG_HEIGHT = 128
IMG_WIDTH = 128
DEFAULT_THRESHOLD = 50.0

# ---------------------------------------------------------------------------
# Configuration Streamlit
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🌊 Surveillance des Crues – RIWA",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Fonctions utilitaires
# ---------------------------------------------------------------------------

@st.cache_resource
def load_unet_model():
    """Charge le modèle U-Net (mis en cache)."""
    import tensorflow as tf
    from partie_a_unet import dice_coefficient, iou_metric
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={
            "dice_coefficient": dice_coefficient,
            "iou_metric": iou_metric,
        },
    )
    return model


def preprocess_image(img_path: str) -> tuple:
    """Retourne (image originale BGR, image prétraitée normalisée)."""
    img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT))
    img_norm = img_resized.astype(np.float32) / 255.0
    return img_rgb, img_norm


def predict_mask(model, img_norm: np.ndarray) -> np.ndarray:
    """Prédit le masque binaire."""
    pred = model.predict(np.expand_dims(img_norm, 0), verbose=0)
    return (pred[0, :, :, 0] > 0.5).astype(np.uint8)


def compute_water_ratio(mask: np.ndarray) -> float:
    return float(np.sum(mask)) / (mask.shape[0] * mask.shape[1]) * 100.0


def load_ground_truth(img_fname: str) -> np.ndarray | None:
    mask_fname = os.path.splitext(img_fname)[0] + ".png"
    mask_path = os.path.join(TEST_MASK_DIR, mask_fname)
    if os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (IMG_WIDTH, IMG_HEIGHT))
        return (mask > 127).astype(np.uint8)
    return None


def create_overlay(img_rgb, mask, alpha=0.4):
    """Crée une superposition colorée du masque sur l'image."""
    img_resized = cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT))
    overlay = img_resized.copy()
    # Colorier les pixels eau en bleu
    water_color = np.array([0, 100, 255], dtype=np.uint8)
    water_mask = mask.astype(bool)
    overlay[water_mask] = (
        overlay[water_mask] * (1 - alpha) + water_color * alpha
    ).astype(np.uint8)
    return overlay


def get_test_images():
    """Liste les images de test triées."""
    return sorted([
        f for f in os.listdir(TEST_IMG_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("🌊 Surveillance des Crues")
st.sidebar.markdown("**Système IoT – Segmentation IA**")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Tableau de bord",
        "🔍 Analyse image",
        "📡 Simulation IoT",
        "📊 Historique & Stats",
        "🚨 Alertes LLM",
    ],
)

threshold = st.sidebar.slider(
    "Seuil d'alerte (%)", min_value=10, max_value=90,
    value=int(DEFAULT_THRESHOLD), step=5,
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Dataset** : RIWA v2\n\n"
    f"**Images test** : {len(get_test_images())}\n\n"
    f"**Modèle** : U-Net (256×256)"
)

# ---------------------------------------------------------------------------
# Page : Tableau de bord
# ---------------------------------------------------------------------------

if page == "🏠 Tableau de bord":
    st.title("🌊 Tableau de Bord – Surveillance des Crues")
    st.markdown(
        "Bienvenue dans le dashboard de surveillance en temps réel "
        "du niveau de la rivière par segmentation d'images et IA."
    )

    col1, col2, col3, col4 = st.columns(4)

    # Charger les stats depuis le log IoT s'il existe
    if os.path.exists(IOT_LOG_PATH):
        with open(IOT_LOG_PATH, "r") as f:
            logs = json.load(f)
        ratios = [r["water_ratio_percent"] for r in logs]
        alerts_count = sum(1 for r in logs if r["status"] == "INONDATION")

        col1.metric("📷 Images analysées", len(logs))
        col2.metric("💧 Taux d'eau moyen", f"{np.mean(ratios):.1f}%")
        col3.metric("📈 Taux max", f"{np.max(ratios):.1f}%")
        col4.metric("🚨 Alertes", alerts_count)

        st.markdown("### 📈 Évolution du taux d'eau")
        df = pd.DataFrame(logs)
        df["index"] = range(1, len(df) + 1)

        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(df["index"], df["water_ratio_percent"], "b-o", markersize=3, label="Taux d'eau")
        ax.axhline(y=threshold, color="r", linestyle="--", label=f"Seuil ({threshold}%)")
        ax.fill_between(
            df["index"], df["water_ratio_percent"], threshold,
            where=(df["water_ratio_percent"] >= threshold),
            alpha=0.3, color="red", label="Zone d'alerte"
        )
        ax.set_xlabel("Image #")
        ax.set_ylabel("Taux d'eau (%)")
        ax.set_title("Évolution du taux d'occupation de l'eau")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

        # Distribution
        st.markdown("### 📊 Distribution des taux d'eau")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        ax2.hist(ratios, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
        ax2.axvline(x=threshold, color="red", linestyle="--", label=f"Seuil ({threshold}%)")
        ax2.set_xlabel("Taux d'eau (%)")
        ax2.set_ylabel("Nombre d'images")
        ax2.legend()
        st.pyplot(fig2)

    else:
        st.warning(
            "⚠️ Aucun log IoT trouvé. Lancez d'abord la **Simulation IoT** "
            "ou exécutez `python partie_b_iot.py`."
        )

# ---------------------------------------------------------------------------
# Page : Analyse d'une image individuelle
# ---------------------------------------------------------------------------

elif page == "🔍 Analyse image":
    st.title("🔍 Analyse d'une Image")

    test_images = get_test_images()
    if not test_images:
        st.error("Aucune image de test trouvée.")
        st.stop()

    selected = st.selectbox("Sélectionnez une image de test", test_images)

    if st.button("🔬 Analyser", type="primary"):
        model = load_unet_model()
        img_path = os.path.join(TEST_IMG_DIR, selected)
        img_rgb, img_norm = preprocess_image(img_path)
        pred_mask = predict_mask(model, img_norm)
        water_ratio = compute_water_ratio(pred_mask)
        gt_mask = load_ground_truth(selected)

        status = "🚨 INONDATION" if water_ratio >= threshold else "✅ NORMAL"
        status_color = "red" if water_ratio >= threshold else "green"

        st.markdown(f"### Résultat : <span style='color:{status_color};font-size:1.5em'>{status}</span>",
                    unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        col1.metric("💧 Taux d'eau", f"{water_ratio:.1f}%")
        col2.metric("🎯 Seuil", f"{threshold}%")

        # Affichage des images
        cols = st.columns(4 if gt_mask is not None else 3)
        cols[0].image(cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT)), caption="Image originale")
        cols[1].image(pred_mask * 255, caption="Masque prédit", clamp=True)
        overlay = create_overlay(img_rgb, pred_mask)
        cols[2].image(overlay, caption="Superposition")
        if gt_mask is not None:
            cols[3].image(gt_mask * 255, caption="Masque réel (GT)", clamp=True)
            gt_ratio = compute_water_ratio(gt_mask)
            st.info(f"📏 Taux d'eau (vérité terrain) : {gt_ratio:.1f}%")

        # Génération d'alerte LLM si inondation
        if water_ratio >= threshold:
            st.markdown("---")
            st.markdown("### 🚨 Génération d'alerte IA")
            with st.spinner("Génération du rapport d'alerte…"):
                from partie_c_llm import generate_alert
                metadata = {
                    "sensor_id": "RIWA-CAM-001",
                    "timestamp": datetime.datetime.now().isoformat(),
                    "image": selected,
                    "water_ratio_percent": water_ratio,
                    "variation_percent": 0,
                    "status": "INONDATION",
                    "threshold": threshold,
                }
                alert = generate_alert(metadata)
            st.text(alert)

# ---------------------------------------------------------------------------
# Page : Simulation IoT
# ---------------------------------------------------------------------------

elif page == "📡 Simulation IoT":
    st.title("📡 Simulation Capteur IoT")
    st.markdown(
        "Simulation du flux IoT : les images de test sont traitées "
        "séquentiellement comme si elles provenaient d'un capteur en temps réel."
    )

    test_images = get_test_images()
    n_images = st.slider("Nombre d'images à traiter", 5, len(test_images), min(50, len(test_images)))
    speed = st.select_slider("Vitesse", options=["Lent", "Normal", "Rapide"], value="Normal")
    delay_map = {"Lent": 1.0, "Normal": 0.3, "Rapide": 0.05}

    if st.button("▶️ Lancer la simulation", type="primary"):
        model = load_unet_model()

        progress_bar = st.progress(0)
        status_placeholder = st.empty()
        chart_placeholder = st.empty()
        image_placeholder = st.empty()

        sensor_log = []
        ratios = []
        previous_ratio = None

        for idx, fname in enumerate(test_images[:n_images]):
            img_path = os.path.join(TEST_IMG_DIR, fname)
            img_rgb, img_norm = preprocess_image(img_path)
            pred_mask = predict_mask(model, img_norm)
            water_ratio = compute_water_ratio(pred_mask)

            variation = 0.0 if previous_ratio is None else water_ratio - previous_ratio
            previous_ratio = water_ratio
            status = "INONDATION" if water_ratio >= threshold else "NORMAL"

            record = {
                "sensor_id": "RIWA-CAM-001",
                "timestamp": datetime.datetime.now().isoformat(),
                "image": fname,
                "water_ratio_percent": round(water_ratio, 2),
                "variation_percent": round(variation, 2),
                "status": status,
                "threshold": threshold,
            }
            sensor_log.append(record)
            ratios.append(water_ratio)

            # Mise à jour de l'interface
            progress_bar.progress((idx + 1) / n_images)

            status_emoji = "🚨" if status == "INONDATION" else "✅"
            status_placeholder.markdown(
                f"**Image {idx+1}/{n_images}** : `{fname}` | "
                f"💧 {water_ratio:.1f}% | Δ {variation:+.1f}% | {status_emoji} {status}"
            )

            # Graphique temps réel
            fig, ax = plt.subplots(figsize=(10, 3))
            ax.plot(range(1, len(ratios)+1), ratios, "b-o", markersize=2)
            ax.axhline(y=threshold, color="r", linestyle="--", alpha=0.7)
            ax.fill_between(
                range(1, len(ratios)+1), ratios, threshold,
                where=[r >= threshold for r in ratios],
                alpha=0.3, color="red"
            )
            ax.set_xlim(1, n_images)
            ax.set_ylim(0, 100)
            ax.set_ylabel("Eau %")
            ax.grid(True, alpha=0.3)
            chart_placeholder.pyplot(fig)
            plt.close(fig)

            # Affichage image + masque
            overlay = create_overlay(img_rgb, pred_mask)
            cols = image_placeholder.columns(3)
            cols[0].image(cv2.resize(img_rgb, (IMG_WIDTH, IMG_HEIGHT)), caption="Capture")
            cols[1].image(pred_mask * 255, caption="Masque eau", clamp=True)
            cols[2].image(overlay, caption="Overlay")

            time.sleep(delay_map[speed])

        # Sauvegarder le log
        with open(IOT_LOG_PATH, "w", encoding="utf-8") as f:
            json.dump(sensor_log, f, indent=2, ensure_ascii=False)

        # Résumé
        st.success("✅ Simulation terminée !")
        alerts_count = sum(1 for r in sensor_log if r["status"] == "INONDATION")
        c1, c2, c3 = st.columns(3)
        c1.metric("Images traitées", len(sensor_log))
        c2.metric("Taux moyen", f"{np.mean(ratios):.1f}%")
        c3.metric("Alertes", alerts_count)

# ---------------------------------------------------------------------------
# Page : Historique & Statistiques
# ---------------------------------------------------------------------------

elif page == "📊 Historique & Stats":
    st.title("📊 Historique & Statistiques")

    if not os.path.exists(IOT_LOG_PATH):
        st.warning("Aucun historique disponible. Lancez la simulation IoT d'abord.")
        st.stop()

    with open(IOT_LOG_PATH, "r") as f:
        logs = json.load(f)

    df = pd.DataFrame(logs)
    df["index"] = range(1, len(df) + 1)
    df["is_flood"] = df["status"] == "INONDATION"

    st.markdown("### 📋 Données brutes")
    st.dataframe(
        df[["image", "water_ratio_percent", "variation_percent", "status", "ground_truth_ratio"]],
        use_container_width=True,
        height=400,
    )

    st.markdown("### 📈 Statistiques descriptives")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Taux d'eau (%)**")
        st.write(df["water_ratio_percent"].describe())

    with col2:
        st.markdown("**Répartition des statuts**")
        status_counts = df["status"].value_counts()
        fig, ax = plt.subplots(figsize=(4, 4))
        colors = ["#2ecc71" if s == "NORMAL" else "#e74c3c" for s in status_counts.index]
        ax.pie(status_counts.values, labels=status_counts.index, colors=colors,
               autopct="%1.1f%%", startangle=90)
        ax.set_title("Normal vs Inondation")
        st.pyplot(fig)

    # Comparaison prédiction vs vérité terrain
    if "ground_truth_ratio" in df.columns and df["ground_truth_ratio"].notna().any():
        st.markdown("### 🎯 Prédiction vs Vérité terrain")
        df_gt = df[df["ground_truth_ratio"].notna()].copy()
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.scatter(df_gt["ground_truth_ratio"], df_gt["water_ratio_percent"],
                   alpha=0.6, c="steelblue", edgecolors="white")
        ax.plot([0, 100], [0, 100], "r--", alpha=0.5, label="Parfaite corrélation")
        ax.set_xlabel("Vérité terrain (%)")
        ax.set_ylabel("Prédiction (%)")
        ax.set_title("Corrélation prédiction vs vérité terrain")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

# ---------------------------------------------------------------------------
# Page : Alertes LLM
# ---------------------------------------------------------------------------

elif page == "🚨 Alertes LLM":
    st.title("🚨 Alertes IA Génératives")
    st.markdown(
        "Génération automatique de rapports d'alerte via LLM "
        "pour les situations d'inondation détectées."
    )

    # Choix du provider
    provider = st.selectbox(
        "Provider LLM",
        ["fallback (local)", "openai", "huggingface", "ollama"],
    )
    os.environ["LLM_PROVIDER"] = provider.split(" ")[0]

    if provider.startswith("openai"):
        api_key = st.text_input("Clé API OpenAI", type="password")
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    elif provider.startswith("huggingface"):
        hf_token = st.text_input("Token HuggingFace", type="password")
        if hf_token:
            os.environ["HF_API_TOKEN"] = hf_token

    st.markdown("---")

    # Alertes depuis le log
    if os.path.exists(IOT_LOG_PATH):
        with open(IOT_LOG_PATH, "r") as f:
            logs = json.load(f)

        anomalies = [r for r in logs if r["status"] == "INONDATION"]

        if anomalies:
            st.warning(f"🚨 {len(anomalies)} anomalie(s) détectée(s)")

            selected_anomaly = st.selectbox(
                "Choisir une anomalie",
                range(len(anomalies)),
                format_func=lambda i: (
                    f"#{i+1} – {anomalies[i]['image']} "
                    f"({anomalies[i]['water_ratio_percent']}%)"
                ),
            )

            if st.button("📝 Générer le rapport d'alerte", type="primary"):
                with st.spinner("Génération en cours…"):
                    from partie_c_llm import generate_alert, save_alert
                    metadata = anomalies[selected_anomaly]
                    alert_text = generate_alert(metadata)
                    save_alert(metadata, alert_text)

                st.text(alert_text)
        else:
            st.success("✅ Aucune anomalie détectée dans le dernier scan.")
    else:
        st.info("Lancez la simulation IoT pour générer des données.")

    # Historique des alertes
    st.markdown("---")
    st.markdown("### 📜 Historique des alertes générées")
    if os.path.exists(ALERTS_LOG_PATH):
        with open(ALERTS_LOG_PATH, "r") as f:
            alerts = json.load(f)
        for i, alert in enumerate(reversed(alerts[-10:]), 1):
            with st.expander(f"Alerte #{i} – {alert.get('timestamp', 'N/A')[:19]}"):
                st.json(alert.get("metadata", {}))
                st.text(alert.get("alert_text", ""))
    else:
        st.info("Aucune alerte générée pour le moment.")

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.sidebar.markdown("---")
st.sidebar.markdown(
    "🛠️ **Stack** : Python · TensorFlow · OpenCV · Streamlit\n\n"
    "📁 RIWA v2 Dataset\n\n"
    "© 2026 – Système IoT Surveillance des Crues"
)
