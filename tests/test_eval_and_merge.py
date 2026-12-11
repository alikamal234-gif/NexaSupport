"""Tests simples des fonctions de src/eval_and_merge.py.

Aucun modèle n'est chargé : on teste seulement la logique des messages, le
garde-fou et la vérification des fichiers.

Lancer :

    python tests/test_eval_and_merge.py
"""

import sys
import tempfile
from pathlib import Path

# Permet d'importer le dossier src/ depuis n'importe où.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval_and_merge import (  # noqa: E402
    REPONSE_SECURITE,
    build_messages,
    check_merged_model,
    clean_reply,
)


def test_build_messages():
    """Le system prompt est en tête, le nouveau message à la fin."""
    historique = [
        {"role": "user", "content": "My order is late."},
        {"role": "assistant", "content": "Which order number?"},
    ]
    messages = build_messages("You are NexaSupport.", historique, "ORD-12345")

    assert len(messages) == 4
    assert messages[0] == {"role": "system", "content": "You are NexaSupport."}
    assert messages[1]["content"] == "My order is late."
    assert messages[-1] == {"role": "user", "content": "ORD-12345"}
    print("ok  build_messages")


def test_clean_reply():
    """Un numéro inventé est remplacé, un numéro fourni par le client est gardé."""
    # Numéro inventé -> réponse remplacée.
    assert clean_reply("Your order ORD-12345 is late.", "I want to cancel") == REPONSE_SECURITE

    # Numéro écrit par le client -> réponse gardée.
    texte = "Your order ORD-12345 is late."
    assert clean_reply(texte, "my order is ORD-12345") == texte

    # Aucun numéro -> réponse gardée.
    texte = "Refunds take 5 to 10 business days."
    assert clean_reply(texte, "how long?") == texte

    print("ok  clean_reply")


def test_check_merged_model():
    """Les 3 fichiers doivent être présents."""
    with tempfile.TemporaryDirectory() as dossier:
        for nom in ("model.safetensors", "config.json", "tokenizer.json"):
            (Path(dossier) / nom).write_text("x")
        assert check_merged_model(dossier) is True

        # Si un fichier manque, une erreur est levée.
        (Path(dossier) / "tokenizer.json").unlink()
        try:
            check_merged_model(dossier)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("tokenizer.json manquant doit lever une erreur")

    print("ok  check_merged_model")


if __name__ == "__main__":
    test_build_messages()
    test_clean_reply()
    test_check_merged_model()
    print("\nTous les tests passent.")
