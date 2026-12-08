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


def split_dataset(df, seed=SEED):
    """Découpe en train / validation / test (80 % / 10 % / 10 %).

    Deux précautions :

    1. Le split se fait par *instruction*, pas par ligne. Une même instruction
       peut avoir plusieurs réponses (989 cas dans ce dataset, jusqu'à 8
       variantes). Si on découpe les lignes au hasard, la même question peut
       atterrir dans le train ET dans le test, et le modèle aurait déjà vu la
       réponse : les scores ROUGE-L seraient artificiellement bons. On découpe
       donc la liste des instructions uniques, puis on rattache toutes les
       lignes d'une instruction au même ensemble.

    2. Le split est stratifié sur `category`. Chaque instruction n'a qu'une
       seule catégorie, donc la stratification reste valable après
       regroupement. Sans elle, une catégorie peu fréquente (CANCEL, 950
       lignes) pourrait être sous-représentée dans le test.
    """
    from sklearn.model_selection import train_test_split

    # Une ligne par instruction unique, avec sa catégorie.
    groups = df.groupby("instruction", as_index=False)["category"].first()

    train_groups, temp_groups = train_test_split(
        groups,
        test_size=0.2,
        random_state=seed,
        stratify=groups["category"],
    )
    val_groups, test_groups = train_test_split(
        temp_groups,
        test_size=0.5,
        random_state=seed,
        stratify=temp_groups["category"],
    )

    def keep(group_frame):
        instructions = set(group_frame["instruction"])
        return df[df["instruction"].isin(instructions)].reset_index(drop=True)

    return keep(train_groups), keep(val_groups), keep(test_groups)


def check_no_leakage(train_df, val_df, test_df):
    """Vérifie qu'aucune instruction ne se retrouve dans deux ensembles.

    À appeler juste après `split_dataset`. Si cette fonction renvoie des
    ensembles vides, le split est propre.
    """
    train_set = set(train_df["instruction"])
    val_set = set(val_df["instruction"])
    test_set = set(test_df["instruction"])

    return {
        "train_et_validation": sorted(train_set & val_set),
        "train_et_test": sorted(train_set & test_set),
        "validation_et_test": sorted(val_set & test_set),
    }


def print_split_summary(train_df, val_df, test_df):
    """Affiche la taille des trois ensembles et leur répartition par catégorie."""
    total = len(train_df) + len(val_df) + len(test_df)
    for name, part in [("train", train_df), ("validation", val_df), ("test", test_df)]:
        pct = 100 * len(part) / total
        print(f"{name:<11} {len(part):>6} exemples  ({pct:5.1f} %)")

    print("\nRépartition des catégories :")
    summary = pd.DataFrame(
        {
            "train": train_df["category"].value_counts(normalize=True),
            "validation": val_df["category"].value_counts(normalize=True),
            "test": test_df["category"].value_counts(normalize=True),
        }
    ).round(3)
    print(summary.to_string())
