"""Préparation du dataset et helpers pour la baseline.

Ce module contient les fonctions utilisées dans le notebook
`01_preparation_donnees.ipynb`. On les sort du notebook pour pouvoir les
réutiliser et les tester sans relancer tout le notebook.

Dataset source :
bitext/Bitext-customer-support-llm-chatbot-training-dataset
Colonnes : flags, instruction, category, intent, response
"""

import re

import pandas as pd
from datasets import load_dataset

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# Graine fixe : sans elle, le split change à chaque exécution et on ne peut
# plus comparer deux runs d'entraînement entre eux.
SEED = 42

# Regex des placeholders métier du type {{Order Number}}.
PLACEHOLDER_RE = re.compile(r"\{\{.*?\}\}")


def load_raw_dataset():
    """Charge le dataset Bitext et le renvoie en DataFrame pandas."""
    dataset = load_dataset(DATASET_NAME)
    return dataset["train"].to_pandas()


def find_placeholders(texts):
    """Renvoie l'ensemble des placeholders trouvés dans une colonne de textes."""
    found = set()
    for text in texts:
        found.update(PLACEHOLDER_RE.findall(text))
    return found
