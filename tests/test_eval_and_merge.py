"""Tests de la logique conversationnelle et des garde-fous de l'étape 8.

Ces tests ne chargent aucun modèle : ils couvrent la partie du module qui
décide *quoi* envoyer au modèle et *quoi* renvoyer à l'utilisateur. C'est
précisément là que se jouent l'historique multi-tours et la protection contre
les données privées inventées.

Exécution :

    python tests/test_eval_and_merge.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.eval_and_merge import (  # noqa: E402
    ACTION_CORRECTION,
    IDENTIFIER_FALLBACK,
    apply_guardrails,
    build_chat_messages,
    conversation_text,
    find_unbacked_identifiers,
    record_turn,
    truncate_history,
)

SYSTEM = "You are NexaSupport, a customer support assistant."
CHECKS = 0


def check(condition: bool, label: str) -> None:
    """Vérifie une assertion et affiche le résultat."""
    global CHECKS
    CHECKS += 1
    if not condition:
        raise AssertionError(f"ÉCHEC — {label}")
    print(f"  ok  {label}")


# --- Historique -------------------------------------------------------------


def test_build_chat_messages() -> None:
    print("build_chat_messages")
    history = [
        {"role": "user", "content": "My order is late."},
        {"role": "assistant", "content": "Which order number?"},
    ]
    messages = build_chat_messages(history, "  ORD-12345  ", SYSTEM)

    check(messages[0]["role"] == "system", "le system prompt ouvre la conversation")
    check(messages[0]["content"] == SYSTEM.strip(), "le system prompt est nettoyé")
    check(len(messages) == 4, "system + 2 tours d'historique + tour courant")
    check(messages[1]["content"] == "My order is late.", "l'historique est conservé")
    check(messages[-1]["role"] == "user", "le tour courant termine la liste")
    check(messages[-1]["content"] == "ORD-12345", "le message est débarrassé des espaces")


def test_record_turn() -> None:
    print("record_turn")
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    original = list(history)
    updated = record_turn(history, "c", "d")

    check(history == original, "l'historique d'origine n'est pas muté")
    check(len(updated) == 4, "le tour ajoute deux messages")
    check(updated[-2] == {"role": "user", "content": "c"}, "le message utilisateur est ajouté")
    check(updated[-1] == {"role": "assistant", "content": "d"}, "la réponse est ajoutée")
    check(updated is not history, "une nouvelle liste est renvoyée")


def test_truncate_history() -> None:
    print("truncate_history")
    history = []
    for i in range(10):
        history = record_turn(history, f"q{i}", f"r{i}")

    trimmed = truncate_history(history, max_turns=3)
    check(len(trimmed) == 6, "6 messages pour 3 tours conservés")
    check(trimmed[0]["content"] == "q7", "les tours les plus anciens sont coupés")
    check(trimmed[-1]["content"] == "r9", "le tour le plus récent est conservé")
    check(truncate_history(history, max_turns=99) == history, "pas de coupe si l'historique est court")

    try:
        truncate_history(history, max_turns=0)
    except ValueError:
        check(True, "max_turns < 1 est rejeté")
    else:
        check(False, "max_turns < 1 doit lever ValueError")


def test_conversation_text() -> None:
    print("conversation_text")
    history = [
        {"role": "user", "content": "My order is ORD-12345."},
        {"role": "assistant", "content": "I can help with that."},
    ]
    text = conversation_text(history, "It never arrived.")

    check("ORD-12345" in text, "les messages utilisateur sont inclus")
    check("It never arrived." in text, "le tour courant est inclus")
    check("I can help with that." not in text, "les réponses du bot sont exclues")


# --- Garde-fous -------------------------------------------------------------


def test_unbacked_identifiers() -> None:
    print("find_unbacked_identifiers")
    context = "I want to cancel my order."

    check(
        find_unbacked_identifiers("Your order ORD-12345 is on its way.", context)
        == ["ORD-12345"],
        "un numéro de commande inventé est détecté",
    )
    check(
        find_unbacked_identifiers("I sent the details to john@example.com.", context)
        == ["john@example.com"],
        "une adresse e-mail inventée est détectée",
    )
    check(
        find_unbacked_identifiers("Your tracking number is 123456789012.", context)
        == ["123456789012"],
        "un numéro de suivi inventé est détecté",
    )
    check(
        find_unbacked_identifiers("Call us at +1 (800) 555-0199.", context)
        == ["+1 (800) 555-0199"],
        "un numéro de téléphone inventé est détecté",
    )
    check(
        find_unbacked_identifiers("Your order ORD-12345 is late.", "My order is ORD-12345.")
        == [],
        "un identifiant fourni par le client n'est pas signalé",
    )
    check(
        find_unbacked_identifiers("Your order ord 12345 is late.", "order: ORD-12345")
        == [],
        "la comparaison ignore la casse et les séparateurs",
    )
    check(
        find_unbacked_identifiers("Please share your {{Order Number}}.", context) == [],
        "les placeholders du dataset ne sont pas des données privées",
    )
    check(
        find_unbacked_identifiers("Refunds take 5 to 10 business days.", context) == [],
        "un délai n'est pas confondu avec un identifiant",
    )


def test_apply_guardrails() -> None:
    print("apply_guardrails")
    context = "I want to cancel my order."

    safe, violations = apply_guardrails("Your order ORD-99999 was cancelled.", context)
    check(safe == IDENTIFIER_FALLBACK, "une donnée inventée est remplacée par la clarification")
    check(
        violations == ["hallucinated_identifier:ORD-99999"],
        "la violation d'identifiant est tracée",
    )

    clean = "Refunds usually take 5 to 10 business days."
    safe, violations = apply_guardrails(clean, context)
    check(safe == clean, "une réponse saine n'est pas modifiée")
    check(violations == [], "aucune violation sur une réponse saine")

    safe, violations = apply_guardrails("I have cancelled your order.", context)
    check(safe.endswith(ACTION_CORRECTION), "une action non réalisée est corrigée")
    check(violations == ["unperformed_action"], "la violation d'action est tracée")
    check("I have cancelled your order." in safe, "le contenu utile est conservé")

    safe, violations = apply_guardrails("I've refunded the amount.", context)
    check(violations == ["unperformed_action"], "la contraction I've est reconnue")

    safe, violations = apply_guardrails("Once you've cancelled the order, we refund it.", context)
    check(violations == [], "un conditionnel n'est pas une affirmation d'action")

    safe, violations = apply_guardrails("   ", context)
    check(safe == "   " and violations == [], "une réponse vide passe sans bruit")


def main() -> int:
    tests = (
        test_build_chat_messages,
        test_record_turn,
        test_truncate_history,
        test_conversation_text,
        test_unbacked_identifiers,
        test_apply_guardrails,
    )
    for test in tests:
        test()
        print()

    print(f"{CHECKS} vérifications passées.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
