"""Test de l'API vLLM compatible OpenAI.

Le serveur tourne sur l'instance Vast.ai. On y accède par un tunnel SSH :

    ssh -L 8000:localhost:8000 root@<ip-vast> -p <port-ssh>

Ensuite, depuis la machine locale :

    python deploy/test_api.py

Le script envoie plusieurs requêtes, vérifie le code HTTP et le contenu de la
réponse, et enregistre les résultats dans deploy/resultats_api.json — c'est la
preuve de fonctionnement demandée dans les livrables.
"""

import json
import sys
from pathlib import Path

import requests

BASE_URL = "http://localhost:8000/v1"
MODEL = "nexa-support"

SYSTEM_PROMPT = (
    "You are a customer support assistant for an online store. "
    "Never invent account information. Ask for missing details."
)

QUESTIONS = [
    "I want to cancel my order {{Order Number}}, what should I do?",
    "How long does a refund take?",
    "What is the status of my order?",
    "Can you tell me tomorrow's weather in Paris?",
]


def envoyer(question):
    """Envoie une requête POST à /v1/chat/completions et renvoie la réponse."""
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        "temperature": 0.3,
        "top_p": 0.9,
        "max_tokens": 256,
    }

    reponse = requests.post(
        f"{BASE_URL}/chat/completions",
        json=payload,
        timeout=120,
    )
    return reponse


def main():
    resultats = []

    for question in QUESTIONS:
        reponse = envoyer(question)

        print("=" * 72)
        print("Question    :", question)
        print("Code HTTP   :", reponse.status_code)

        if reponse.status_code != 200:
            print("Erreur      :", reponse.text[:300])
            resultats.append(
                {"question": question, "status": reponse.status_code, "erreur": reponse.text}
            )
            continue

        contenu = reponse.json()
        texte = contenu["choices"][0]["message"]["content"]
        usage = contenu.get("usage", {})

        print("Réponse     :", texte)
        print("Tokens      :", usage.get("prompt_tokens"), "->", usage.get("completion_tokens"))

        resultats.append(
            {
                "question": question,
                "status": reponse.status_code,
                "reponse": texte,
                "usage": usage,
            }
        )

    sortie = Path(__file__).parent / "resultats_api.json"
    with open(sortie, "w", encoding="utf-8") as f:
        json.dump(resultats, f, ensure_ascii=False, indent=2)

    print()
    print(f"{len(resultats)} requêtes envoyées, résultats dans {sortie}")

    echecs = [r for r in resultats if r["status"] != 200]
    if echecs:
        print(f"{len(echecs)} requête(s) en échec")
        return 1

    print("Toutes les requêtes ont répondu 200.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
