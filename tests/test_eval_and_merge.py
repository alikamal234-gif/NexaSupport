"""Tests rapides, sans GPU : garde-fou et verification des fichiers.

    python tests/test_eval_and_merge.py
"""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval_and_merge import (  # noqa: E402
    REPONSE_SECURITE,
    check_merged_model,
    clean_reply,
)

# 1. numero invente par le modele -> reponse remplacee
assert clean_reply("Your order ORD-12345 is late.", "I want to cancel") == REPONSE_SECURITE

# 2. numero donne par le client -> reponse gardee
texte = "Your order ORD-12345 is late."
assert clean_reply(texte, "my order is ORD-12345") == texte

# 3. pas de numero -> reponse gardee
assert clean_reply("Refunds take 5 to 10 days.", "how long?") == "Refunds take 5 to 10 days."

# 4. les 3 fichiers sont presents
with tempfile.TemporaryDirectory() as dossier:
    for nom in ("model.safetensors", "config.json", "tokenizer.json"):
        (Path(dossier) / nom).write_text("x")
    assert check_merged_model(dossier) is True

    # 5. un fichier manquant doit lever une erreur
    (Path(dossier) / "tokenizer.json").unlink()
    try:
        check_merged_model(dossier)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("tokenizer.json manquant doit lever une erreur")

print("tous les tests passent")
