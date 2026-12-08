"""Évaluation : ROUGE-L et export CSV de la comparaison avant / après.

ROUGE-L compare la plus longue sous-séquence commune (LCS) entre la réponse
générée et la réponse de référence. On utilise le F1, qui combine précision
(part de la LCS dans la réponse générée) et rappel (part de la LCS dans la
référence).

Pourquoi ROUGE-L et pas BLEU : sur du texte de support client, l'ordre des
mots compte moins que la présence des bons éléments (numéro de commande,
délai, montant). ROUGE-L est aussi la métrique demandée dans le brief.
"""

import pandas as pd
from rouge_score import rouge_scorer


def compute_rouge_l(reference, prediction):
    """Renvoie (precision, recall, f1) ROUGE-L pour une paire de textes."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = scorer.score(reference, prediction)["rougeL"]
    return scores.precision, scores.recall, scores.fmeasure


def evaluate_responses(references, predictions):
    """Calcule ROUGE-L sur une liste de paires et renvoie les moyennes."""
    precisions, recalls, f1s = [], [], []
    for reference, prediction in zip(references, predictions):
        p, r, f = compute_rouge_l(reference, prediction)
        precisions.append(p)
        recalls.append(r)
        f1s.append(f)

    return {
        "rougeL_precision": sum(precisions) / len(precisions),
        "rougeL_recall": sum(recalls) / len(recalls),
        "rougeL_f1": sum(f1s) / len(f1s),
        "n_examples": len(f1s),
    }


def build_comparison_table(questions, references, base_answers, tuned_answers):
    """Construit le DataFrame de comparaison ligne par ligne.

    C'est ce tableau qu'on exporte en CSV : une ligne par question, avec la
    réponse de référence, la réponse du modèle de base, la réponse du modèle
    fine-tuné et les deux scores ROUGE-L.
    """
    rows = []
    for question, reference, base_answer, tuned_answer in zip(
        questions, references, base_answers, tuned_answers
    ):
        base_f1 = compute_rouge_l(reference, base_answer)[2]
        tuned_f1 = compute_rouge_l(reference, tuned_answer)[2]
        rows.append(
            {
                "question": question,
                "reponse_reference": reference,
                "reponse_base": base_answer,
                "reponse_finetune": tuned_answer,
                "rougeL_base": round(base_f1, 4),
                "rougeL_finetune": round(tuned_f1, 4),
                "delta": round(tuned_f1 - base_f1, 4),
            }
        )
    return pd.DataFrame(rows)
