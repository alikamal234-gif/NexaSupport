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


def clean_dataset(df):
    """Nettoie le DataFrame et renvoie (df_propre, rapport).

    On supprime :
      - les lignes où instruction ou response est vide / NaN,
      - les lignes où l'un des deux ne contient que des espaces,
      - les doublons stricts sur le couple (instruction, response).

    On ne touche pas au contenu : les placeholders et la ponctuation restent
    tels quels, comme demandé dans le brief.
    """
    n_start = len(df)

    # Les colonnes texte peuvent contenir des NaN, on les ramène à "" pour
    # pouvoir appliquer .str.strip() sans erreur.
    df = df.copy()
    df["instruction"] = df["instruction"].fillna("").astype(str)
    df["response"] = df["response"].fillna("").astype(str)

    df = df[df["instruction"].str.strip().str.len() > 0]
    n_after_empty_instruction = len(df)

    df = df[df["response"].str.strip().str.len() > 0]
    n_after_empty_response = len(df)

    df = df.drop_duplicates(subset=["instruction", "response"]).reset_index(drop=True)
    n_after_duplicates = len(df)

    rapport = {
        "lignes_depart": n_start,
        "supprimees_instruction_vide": n_start - n_after_empty_instruction,
        "supprimees_response_vide": n_after_empty_instruction - n_after_empty_response,
        "supprimees_doublons": n_after_empty_response - n_after_duplicates,
        "lignes_finales": n_after_duplicates,
    }
    return df, rapport


def to_prompt_completion(df):
    """Ajoute une colonne `messages` au format conversationnel.

    Le format est celui attendu par le chat template du modèle :
    une liste de dicts {"role": ..., "content": ...}.
    On garde aussi `prompt` et `completion` en texte brut pour l'export CSV.
    """
    df = df.copy()
    df["messages"] = df.apply(
        lambda row: [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]},
        ],
        axis=1,
    )
    df["prompt"] = df["instruction"]
    df["completion"] = df["response"]
    return df
