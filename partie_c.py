"""
=============================================================================
Partie C : IA Générative – Génération d'alertes via LLM
=============================================================================
Ce script :
  1. Reçoit les métadonnées du capteur IoT (taux d'eau, variation, …).
  2. Construit un prompt structuré pour un LLM.
  3. Appelle une API LLM (OpenAI, HuggingFace Inference, ou Ollama local).
  4. Génère et affiche une alerte textuelle expliquant la situation
     et recommandant des actions.

Providers supportés :
  - "openai"      → API OpenAI (nécessite OPENAI_API_KEY)
  - "huggingface" → API HuggingFace Inference (nécessite HF_API_TOKEN)
  - "ollama"      → Serveur Ollama local (http://localhost:11434)
  - "fallback"    → Génération locale basée sur templates (aucune API requise)

Technologies : Python, requests, (optionnel : openai SDK)
=============================================================================
"""

import os
import json
import datetime
import requests

# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------
# Choisir le provider LLM : "openai", "huggingface", "ollama" ou "fallback"
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "fallback")

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-3.5-turbo")

HF_API_TOKEN = os.environ.get("HF_API_TOKEN", "")
HF_MODEL = os.environ.get("HF_MODEL", "mistralai/Mistral-7B-Instruct-v0.2")

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ALERTS_LOG = os.path.join(BASE_DIR, "alerts_log.json")

# ---------------------------------------------------------------------------
# 2. Construction du prompt
# ---------------------------------------------------------------------------

def build_prompt(metadata: dict) -> str:
    """
    Construit un prompt structuré à partir des métadonnées capteur.
    
    Paramètres attendus dans metadata :
      - sensor_id          : identifiant du capteur
      - timestamp          : horodatage de la mesure
      - image              : nom du fichier image
      - water_ratio_percent: taux d'eau en %
      - variation_percent  : variation par rapport à la mesure précédente
      - status             : "NORMAL" ou "INONDATION"
      - threshold          : seuil d'alerte en %
    """
    prompt = f"""Tu es un système expert en gestion des risques d'inondation.
Analyse les données suivantes provenant d'un capteur IoT de surveillance de rivière et génère un rapport d'alerte structuré.

=== DONNÉES DU CAPTEUR ===
- Identifiant capteur : {metadata.get('sensor_id', 'N/A')}
- Horodatage          : {metadata.get('timestamp', 'N/A')}
- Image analysée      : {metadata.get('image', 'N/A')}
- Taux d'eau détecté  : {metadata.get('water_ratio_percent', 0):.1f}%
- Variation           : {metadata.get('variation_percent', 0):+.1f}% par rapport à la mesure précédente
- Seuil d'alerte      : {metadata.get('threshold', 50)}%
- Statut détecté      : {metadata.get('status', 'N/A')}

=== INSTRUCTIONS ===
Génère un rapport d'alerte concis comprenant :
1. **Niveau de risque** : Faible / Modéré / Élevé / Critique
2. **Analyse de la situation** : Explication de ce que les données indiquent
3. **Tendance** : La situation s'améliore, se stabilise ou se détériore (basé sur la variation)
4. **Recommandations** : Actions concrètes à prendre (évacuation, surveillance, etc.)
5. **Message pour la population** : Un message clair destiné aux habitants de la zone

Réponds en français. Sois précis et factuel."""

    return prompt

# ---------------------------------------------------------------------------
# 3. Appels aux différents providers LLM
# ---------------------------------------------------------------------------

def call_openai(prompt: str) -> str:
    """Appel à l'API OpenAI ChatCompletion."""
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY non définie. Exportez la variable d'environnement.")

    headers = {
        "Authorization": f"Bearer {OPENAI_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OPENAI_MODEL,
        "messages": [
            {"role": "system", "content": "Tu es un expert en gestion des risques d'inondation."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "max_tokens": 800,
    }
    response = requests.post(
        "https://api.openai.com/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def call_huggingface(prompt: str) -> str:
    """Appel à l'API HuggingFace Inference."""
    if not HF_API_TOKEN:
        raise ValueError("HF_API_TOKEN non défini. Exportez la variable d'environnement.")

    headers = {"Authorization": f"Bearer {HF_API_TOKEN}"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 800, "temperature": 0.7},
    }
    url = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    response = requests.post(url, headers=headers, json=payload, timeout=60)
    response.raise_for_status()
    result = response.json()
    if isinstance(result, list) and len(result) > 0:
        return result[0].get("generated_text", str(result))
    return str(result)


def call_ollama(prompt: str) -> str:
    """Appel au serveur Ollama local."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json=payload,
        timeout=120,
    )
    response.raise_for_status()
    return response.json().get("response", "")


def call_fallback(prompt: str, metadata: dict) -> str:
    """
    Génération locale basée sur des templates (aucune API externe requise).
    Idéal pour les démonstrations sans clé API.
    """
    water_ratio = metadata.get("water_ratio_percent", 0)
    variation = metadata.get("variation_percent", 0)
    status = metadata.get("status", "NORMAL")
    sensor_id = metadata.get("sensor_id", "N/A")
    timestamp = metadata.get("timestamp", "N/A")
    image = metadata.get("image", "N/A")
    threshold = metadata.get("threshold", 50)

    # Déterminer le niveau de risque
    if water_ratio >= 80:
        risk_level = "CRITIQUE"
        risk_emoji = "🔴"
    elif water_ratio >= 60:
        risk_level = "ÉLEVÉ"
        risk_emoji = "🟠"
    elif water_ratio >= threshold:
        risk_level = "MODÉRÉ"
        risk_emoji = "🟡"
    else:
        risk_level = "FAIBLE"
        risk_emoji = "🟢"

    # Tendance
    if variation > 5:
        trend = "EN HAUSSE RAPIDE ↑↑"
        trend_analysis = "Le niveau d'eau est en augmentation rapide, indiquant une détérioration significative de la situation."
    elif variation > 1:
        trend = "EN HAUSSE ↑"
        trend_analysis = "Le niveau d'eau augmente progressivement. La vigilance est recommandée."
    elif variation < -5:
        trend = "EN BAISSE RAPIDE ↓↓"
        trend_analysis = "Le niveau d'eau diminue rapidement, la situation s'améliore."
    elif variation < -1:
        trend = "EN BAISSE ↓"
        trend_analysis = "Le niveau d'eau diminue légèrement, signe d'une amélioration progressive."
    else:
        trend = "STABLE →"
        trend_analysis = "Le niveau d'eau reste stable par rapport à la dernière mesure."

    # Recommandations selon le niveau
    if risk_level == "CRITIQUE":
        recommendations = (
            "• ÉVACUATION IMMÉDIATE des zones inondables\n"
            "• Activation du plan ORSEC\n"
            "• Fermeture des routes et ponts à risque\n"
            "• Déploiement des équipes de secours\n"
            "• Alerte à la population via tous les canaux (sirènes, SMS, médias)"
        )
        population_msg = (
            "⚠️ ALERTE MAXIMALE : Quittez immédiatement les zones basses et les abords "
            "de la rivière. Rendez-vous aux points de rassemblement. N'essayez pas de "
            "traverser les zones inondées à pied ou en véhicule."
        )
    elif risk_level == "ÉLEVÉ":
        recommendations = (
            "• Préparer l'évacuation des zones les plus exposées\n"
            "• Renforcer la surveillance avec des mesures toutes les 5 minutes\n"
            "• Alerter les services d'urgence\n"
            "• Sécuriser les infrastructures critiques\n"
            "• Informer la population des consignes de sécurité"
        )
        population_msg = (
            "⚠️ VIGILANCE ÉLEVÉE : Préparez un kit d'urgence et restez informés. "
            "Éloignez-vous des berges et des zones inondables. Suivez les consignes "
            "des autorités locales."
        )
    elif risk_level == "MODÉRÉ":
        recommendations = (
            "• Augmenter la fréquence de surveillance à toutes les 15 minutes\n"
            "• Vérifier les dispositifs de protection (digues, barrages)\n"
            "• Préparer les plans d'évacuation\n"
            "• Informer les services municipaux"
        )
        population_msg = (
            "ℹ️ VIGILANCE MODÉRÉE : Le niveau de la rivière est supérieur à la normale. "
            "Évitez de vous approcher des berges et restez informés des bulletins météo."
        )
    else:
        recommendations = (
            "• Maintenir la surveillance standard\n"
            "• Aucune action immédiate requise\n"
            "• Vérification de routine des capteurs"
        )
        population_msg = (
            "✅ Situation normale. Aucune inquiétude. Le niveau de la rivière est "
            "dans les valeurs habituelles."
        )

    report = f"""
{'='*60}
{risk_emoji} RAPPORT D'ALERTE – SURVEILLANCE DES CRUES {risk_emoji}
{'='*60}

📍 Capteur : {sensor_id}
🕐 Date/Heure : {timestamp}
🖼️  Image : {image}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. NIVEAU DE RISQUE : {risk_level}
   Taux d'eau détecté : {water_ratio:.1f}% (seuil : {threshold}%)

2. ANALYSE DE LA SITUATION :
   {'Le capteur détecte un taux anormalement élevé de surface en eau, dépassant le seuil critique.' if status == 'INONDATION' else 'Le taux de surface en eau reste dans les limites normales.'}
   Surface couverte par l'eau : {water_ratio:.1f}% de l'image analysée.

3. TENDANCE : {trend}
   Variation : {variation:+.1f}% par rapport à la mesure précédente.
   {trend_analysis}

4. RECOMMANDATIONS :
{recommendations}

5. MESSAGE POUR LA POPULATION :
   {population_msg}

{'='*60}
"""
    return report

# ---------------------------------------------------------------------------
# 4. Fonction principale de génération d'alerte
# ---------------------------------------------------------------------------

def generate_alert(metadata: dict) -> str:
    """
    Génère une alerte textuelle à partir des métadonnées capteur.
    Utilise le provider LLM configuré.
    
    Returns:
        str : Le texte de l'alerte générée.
    """
    prompt = build_prompt(metadata)
    provider = LLM_PROVIDER.lower()

    print(f"[LLM] Provider : {provider}")

    try:
        if provider == "openai":
            alert_text = call_openai(prompt)
        elif provider == "huggingface":
            alert_text = call_huggingface(prompt)
        elif provider == "ollama":
            alert_text = call_ollama(prompt)
        else:
            alert_text = call_fallback(prompt, metadata)
    except Exception as e:
        print(f"[LLM] Erreur avec le provider '{provider}' : {e}")
        print("[LLM] Basculement vers le mode fallback (templates locaux).")
        alert_text = call_fallback(prompt, metadata)

    return alert_text


def save_alert(metadata: dict, alert_text: str):
    """Sauvegarde l'alerte dans le fichier de log JSON."""
    record = {
        "timestamp": datetime.datetime.now().isoformat(),
        "metadata": metadata,
        "alert_text": alert_text,
    }

    existing = []
    if os.path.exists(ALERTS_LOG):
        with open(ALERTS_LOG, "r", encoding="utf-8") as f:
            existing = json.load(f)

    existing.append(record)

    with open(ALERTS_LOG, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2, ensure_ascii=False)

    print(f"[LLM] Alerte enregistrée dans {ALERTS_LOG}")

# ---------------------------------------------------------------------------
# 5. Traitement des anomalies depuis le log IoT
# ---------------------------------------------------------------------------

def process_iot_log(log_path: str = None):
    """
    Lit le journal IoT et génère des alertes pour chaque anomalie détectée.
    """
    if log_path is None:
        log_path = os.path.join(BASE_DIR, "iot_sensor_log.json")

    if not os.path.exists(log_path):
        print(f"[ERREUR] Fichier journal introuvable : {log_path}")
        print("         Exécutez d'abord la Partie B (simulation IoT).")
        return

    with open(log_path, "r", encoding="utf-8") as f:
        sensor_log = json.load(f)

    anomalies = [r for r in sensor_log if r["status"] == "INONDATION"]

    print(f"[LLM] {len(anomalies)} anomalie(s) détectée(s) sur {len(sensor_log)} mesures.")

    if not anomalies:
        print("[LLM] Aucune anomalie – pas d'alerte à générer.")
        return

    # Générer une alerte pour les 5 premières anomalies (limite pour la démo)
    for i, metadata in enumerate(anomalies[:5], start=1):
        print(f"\n{'='*60}")
        print(f"ALERTE {i}/{min(len(anomalies), 5)}")
        print(f"{'='*60}")
        alert_text = generate_alert(metadata)
        print(alert_text)
        save_alert(metadata, alert_text)

    if len(anomalies) > 5:
        print(f"\n[LLM] … et {len(anomalies) - 5} autres anomalies.")
        # Générer un résumé global
        summary_metadata = {
            "sensor_id": sensor_log[0].get("sensor_id", "N/A"),
            "timestamp": datetime.datetime.now().isoformat(),
            "image": "RÉSUMÉ GLOBAL",
            "water_ratio_percent": np.mean([a["water_ratio_percent"] for a in anomalies]),
            "variation_percent": 0,
            "status": "INONDATION",
            "threshold": anomalies[0].get("threshold", 50),
        }
        import numpy as np
        summary_metadata["water_ratio_percent"] = float(
            np.mean([a["water_ratio_percent"] for a in anomalies])
        )
        print(f"\n{'='*60}")
        print("RÉSUMÉ GLOBAL DES ALERTES")
        print(f"{'='*60}")
        alert_text = generate_alert(summary_metadata)
        print(alert_text)
        save_alert(summary_metadata, alert_text)


def main():
    print("=" * 60)
    print("PARTIE C – IA Générative : Génération d'alertes LLM")
    print("=" * 60)
    process_iot_log()


if __name__ == "__main__":
    import numpy as np
    main()
