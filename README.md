# CustomerSupport AI
### Du fine-tuning QLoRA au déploiement d'un chatbot intelligent

## 1. Présentation du projet

**CustomerSupport AI** est un chatbot de support client obtenu en adaptant un
LLM pré-entraîné à un domaine métier précis : les commandes, remboursements,
paiements, livraisons et réclamations.

Le projet couvre toute la chaîne, de l'exploration du dataset jusqu'à une API
de génération déployée : préparation des données, fine-tuning **QLoRA**,
évaluation comparative, fusion de l'adaptateur, interface **Gradio**, serveur
**vLLM** et tests **Postman**.

## 2. Objectifs

- Distinguer prompt engineering, fine-tuning et RAG, et justifier le choix du fine-tuning ici.
- Comprendre les Transformers decoder-only, le tokenizer et le format conversationnel.
- Comprendre la quantification 4 bits et LoRA, puis entraîner un modèle avec QLoRA.
- Évaluer le modèle, sauvegarder l'adaptateur et fusionner les poids.
- Créer un chatbot, déployer le modèle avec vLLM et exposer une API compatible OpenAI.
- Documenter les choix techniques, les limites et les risques.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| PyTorch | Calcul et entraînement |
| Hugging Face Transformers | Chargement du modèle et du tokenizer |
| Hugging Face Datasets | Chargement du dataset Bitext |
| BitsAndBytes | Quantification 4 bits (NF4) |
| PEFT | Adaptateur LoRA et fusion |
| TRL (`SFTTrainer`) | Entraînement supervisé |
| Pandas / scikit-learn | Préparation des données et split |
| ROUGE-L | Évaluation des réponses |
| Gradio | Interface chatbot |
| vLLM | Inférence et déploiement |
| Postman | Tests de l'API |
| Git / GitHub | Gestion du code source |

## 4. Pipeline

| Étape | Contenu | Fichier |
|---|---|---|
| 1 | Exploration et vérification du dataset | `notebooks/01_preparation_donnees.ipynb` |
| 2 | Nettoyage et format prompt / completion | idem |
| 3 | Split train / validation / test et tokenisation | idem |
| 4 | Chargement de Llama-3.2-3B et baseline | `notebooks/02_finetuning_qlora.ipynb` |
| 5 | Configuration et entraînement QLoRA | idem |
| 6 | Évaluation ROUGE-L avant / après | idem |
| 7 | Fusion de l'adaptateur et export BF16 | `notebooks/03_fusion_export.ipynb` |
| 8 | Chatbot Gradio | `app/chatbot_gradio.py` |
| 9 | Déploiement vLLM | `deploy/serve_vllm.sh` |
| 10 | Tests de l'API | `deploy/test_api.py`, collection Postman |

Les étapes 1 à 3 tournent sur CPU. **Les étapes 4 à 7 nécessitent un GPU** et
s'exécutent sur Vast.ai.

## 5. Structure du projet

```text
NexaSupport/
│
├── notebooks/
│   ├── 01_preparation_donnees.ipynb   # étapes 1-3 (exécuté)
│   ├── 02_finetuning_qlora.ipynb      # étapes 4-6 (GPU)
│   └── 03_fusion_export.ipynb         # étape 7 (GPU)
│
├── src/
│   ├── data_and_baseline.py           # chargement, nettoyage, split
│   ├── prompts.py                     # system prompt partagé
│   ├── generation.py                  # chargement du modèle et génération
│   └── evaluation.py                  # ROUGE-L et export CSV
│
├── app/
│   └── chatbot_gradio.py              # interface Gradio
│
├── deploy/
│   ├── serve_vllm.sh                  # lancement du serveur vLLM
│   ├── test_api.py                    # test de l'API en Python
│   └── NexaSupport.postman_collection.json
│
├── docs/
│   └── notes_techniques.md            # choix, limites, risques
│
├── data/                              # généré par le notebook 01 (non versionné)
├── outputs/                           # adaptateur et modèle fusionné (non versionné)
├── evaluation/                        # CSV de comparaison (versionné)
│
├── requirements.txt
├── .gitignore
└── README.md
```

`data/` et `outputs/` sont ignorés par Git : ce sont des artefacts volumineux,
régénérables en relançant les notebooks.

## 6. Installation

### Prérequis

- Python 3.10+
- Un compte Hugging Face avec l'accès à `meta-llama/Llama-3.2-3B-Instruct` accordé
- Pour les étapes 4 à 7 : une instance GPU sur Vast.ai (16 Go de VRAM minimum)

### Environnement

```bash
git clone https://github.com/alikamal234-gif/NexaSupport.git
cd NexaSupport

python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate

pip install -r requirements.txt
```

### Token Hugging Face

Le modèle est à accès restreint. Après avoir accepté la licence sur la page du
modèle, créer un token en lecture sur huggingface.co/settings/tokens puis :

```bash
export HF_TOKEN="hf_..."
```

Le token n'est jamais écrit dans le dépôt : il est lu depuis l'environnement.

## 7. Reproduction pas à pas

### Étape 1 — Préparation des données (CPU)

```bash
jupyter notebook notebooks/01_preparation_donnees.ipynb
```

Le notebook télécharge le dataset Bitext, l'explore, le nettoie, le découpe et
exporte `data/train.csv`, `data/validation.csv` et `data/test.csv`.

### Étapes 2 et 3 — Fine-tuning et évaluation (GPU)

Sur l'instance Vast.ai :

```bash
export HF_TOKEN="hf_..."
jupyter notebook notebooks/02_finetuning_qlora.ipynb
```

Produit :
- `outputs/lora_adapter/` — l'adaptateur LoRA (~40 Mo)
- `outputs/checkpoints/` — les checkpoints intermédiaires
- `evaluation/comparaison_avant_apres.csv` — la comparaison baseline / fine-tuné

### Étape 4 — Fusion du modèle (GPU)

```bash
jupyter notebook notebooks/03_fusion_export.ipynb
```

Produit `outputs/merged_model/` (~6 Go, BF16), chargeable sans PEFT.

### Étape 5 — Chatbot Gradio

```bash
python app/chatbot_gradio.py
```

L'interface écoute sur le port 7860. `MODEL_PATH` permet de charger un autre
modèle, par exemple la baseline pour comparer en direct.

### Étapes 6 et 7 — Déploiement vLLM et tests de l'API

vLLM s'installe dans un **environnement séparé** (conflits de dépendances avec
Torch) :

```bash
python -m venv ~/venv-vllm
source ~/venv-vllm/bin/activate
pip install vllm

bash deploy/serve_vllm.sh
```

Le serveur écoute sur le port 8000. Depuis la machine locale, ouvrir un tunnel :

```bash
ssh -L 8000:localhost:8000 root@<ip-vast> -p <port-ssh>
```

Puis tester :

```bash
python deploy/test_api.py
```

ou importer `deploy/NexaSupport.postman_collection.json` dans Postman.

## 8. Évaluation

On compare deux modèles sur **les mêmes questions**, avec **les mêmes
paramètres de génération** :

1. `meta-llama/Llama-3.2-3B-Instruct` (baseline)
2. le même modèle après fine-tuning QLoRA

Métrique principale : **ROUGE-L** (plus longue sous-séquence commune, F1). Le
CSV contient, pour chaque question : la réponse de référence, les deux réponses
générées et les deux scores.

Une analyse qualitative complète les scores : ROUGE-L récompense la similarité
de surface, donc une réponse correcte mais formulée autrement est mal notée.
Les questions pièges (statut de commande sans numéro, hors sujet, demande
ambiguë) sont évaluées à la main.

## 9. Résultats

> À compléter après exécution sur Vast.ai.

| Métrique | Baseline | Fine-tuné | Écart |
|---|---|---|---|
| ROUGE-L précision | — | — | — |
| ROUGE-L rappel | — | — | — |
| ROUGE-L F1 | — | — | — |
| Loss de validation | — | — | — |

## 10. Limites et risques

Voir `docs/notes_techniques.md` pour le détail. En résumé :

- **Pas d'accès aux données clients.** Le modèle ne peut pas consulter un vrai
  statut de commande ; il doit demander l'information. C'est une limite de
  conception, pas un défaut du fine-tuning.
- **ROUGE-L mesure la forme, pas la justesse.** Un score élevé ne garantit pas
  une réponse utile.
- **Le dataset est en anglais.** Le chatbot répond en anglais ; un support
  francophone demanderait un autre dataset.
- **Pas de garde-fou de sécurité en production.** Aucun filtre de contenu ni
  limitation de débit n'est implémenté : c'est un projet pédagogique, pas un
  service déployé publiquement.

## 11. Organisation de l'équipe

| Membre | Responsabilité |
|---|---|
| Safaa Chtaoui | Préparation des données et baseline |
| Ali Kamal | Fine-tuning QLoRA et évaluation |
| Ilyas Belhoussain | Fusion du modèle et interface Gradio |
| Miloud Rafya | Déploiement vLLM et tests API |

## 12. Gestion des branches Git

| Branche | Responsable | Contenu |
|---|---|---|
| `feat/data-baseline` | Safaa | Exploration et préparation du dataset |
| `feat/qlora-chatbot-complet` | Ilyas | Pipeline complet, de la préparation au déploiement |

Les modifications sont intégrées dans `main` via une Pull Request.

## 13. Livrables

- [x] Notebook de préparation des données, fine-tuning et évaluation
- [x] Adaptateur LoRA et modèle fusionné (générés sur Vast.ai)
- [x] CSV de comparaison avant / après fine-tuning
- [x] Interface Gradio
- [x] API vLLM testée avec Postman
- [x] Dépôt GitHub documenté et reproductible

---

**Projet : CustomerSupport AI**
**Domaine : Intelligence artificielle / NLP / LLM**
**Approche : Fine-tuning QLoRA et déploiement d'un service IA**
