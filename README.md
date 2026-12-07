# CustomerSupport AI
### Du fine-tuning QLoRA au déploiement d'un chatbot intelligent

## 1. Présentation du projet

**CustomerSupport AI** est un projet d'intelligence artificielle visant à développer un chatbot capable de répondre automatiquement aux demandes des clients.

Le projet consiste à adapter un modèle de langage pré-entraîné (**LLM**) à un contexte de support client grâce au fine-tuning avec **QLoRA**, puis à exposer le modèle sous forme de service exploitable.

L'objectif est de construire une solution complète, depuis la préparation des données jusqu'au déploiement d'une API.

## 2. Objectifs

- Comprendre et exploiter un modèle LLM pré-entraîné.
- Préparer et nettoyer un dataset de support client.
- Effectuer un fine-tuning avec QLoRA.
- Évaluer les performances du modèle avant et après le fine-tuning.
- Fusionner l'adaptateur LoRA avec le modèle de base.
- Développer une interface chatbot avec Gradio.
- Déployer le modèle avec vLLM.
- Tester l'API avec Postman.

## 3. Technologies utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| PyTorch | Calcul et entraînement |
| Hugging Face Transformers | Chargement des modèles |
| Hugging Face Datasets | Préparation des données |
| PEFT | Fine-tuning LoRA / QLoRA |
| BitsAndBytes | Quantification du modèle |
| Pandas | Manipulation des données |
| ROUGE-L | Évaluation des réponses |
| Gradio | Interface chatbot |
| vLLM | Inférence et déploiement |
| Postman | Tests de l'API |
| Git / GitHub | Gestion du code source |
| Jupyter Notebook | Expérimentation et documentation |

## 4. Architecture du projet

Le projet est organisé en quatre grandes phases :

### Phase 1 — Data Preparation & Baseline

- Exploration et nettoyage du dataset.
- Transformation des données en format conversationnel.
- Tokenisation avec le tokenizer du modèle.
- Séparation des données en ensembles d'entraînement et de test.
- Chargement du modèle de base.
- Évaluation initiale pour établir une baseline.

### Phase 2 — Fine-Tuning QLoRA & Evaluation

- Configuration de la quantification 4-bit.
- Configuration des paramètres LoRA.
- Entraînement du modèle.
- Sauvegarde de l'adaptateur LoRA.
- Évaluation avec la métrique ROUGE-L.
- Comparaison entre le modèle de base et le modèle fine-tuné.

### Phase 3 — Merge & Gradio

- Chargement du modèle de base et de l'adaptateur LoRA.
- Fusion de l'adaptateur avec le modèle.
- Export du modèle final au format BF16.
- Développement d'une interface chatbot avec Gradio.
- Tests des conversations.

### Phase 4 — API Deployment

- Préparation de l'environnement vLLM.
- Lancement du serveur d'inférence.
- Configuration d'une API compatible avec OpenAI.
- Mise en place d'un tunnel SSH si nécessaire.
- Tests des endpoints avec Postman.
- Réalisation d'un benchmark.

## 5. Structure du projet

```text
CustomerSupport-AI/
│
├── main.ipynb
│
├── src/
│   ├── data_and_baseline.py
│   ├── qlora_training.py
│   ├── eval_and_merge.py
│   └── chatbot_deploy.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── base/
│   ├── adapters/
│   └── merged/
│
├── outputs/
│   ├── evaluations/
│   └── benchmarks/
│
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

> Les dossiers `data/`, `models/` et `outputs/` représentent l'organisation recommandée des fichiers générés pendant le projet.

## 6. Fonctions principales

Les fonctions suivantes constituent les principales fonctionnalités à développer.

### 6.1 Préparation des données

```python
def load_and_clean_data(
    dataset_name: str,
    system_prompt: str
) -> Dataset:
    pass
```

```python
def tokenize_and_split(
    dataset: Dataset,
    model_id: str,
    max_length: int = 512,
    seed: int = 42
) -> tuple[DatasetDict, AutoTokenizer]:
    pass
```

### 6.2 Chargement du modèle et baseline

```python
def load_model_and_baseline(
    model_id: str,
    test_prompts: list[str],
    system_prompt: str,
    max_new_tokens: int = 256
) -> tuple[AutoModelForCausalLM, list[dict]]:
    pass
```

### 6.3 Fine-tuning QLoRA

```python
def train_qlora(
    base_model,
    tokenizer,
    dataset_splits: DatasetDict,
    output_dir: str,
    num_epochs: int = 2
) -> tuple[PeftModel, str]:
    pass
```

### 6.4 Évaluation

```python
def evaluate_rouge_l(
    base_model,
    ft_model,
    tokenizer,
    test_dataset: Dataset,
    system_prompt: str,
    csv_path: str,
    n_samples: int = 40
) -> pd.DataFrame:
    pass
```

### 6.5 Fusion du modèle

```python
def merge_and_export_model(
    model_id: str,
    adapter_path: str,
    merged_dir: str
) -> str:
    pass
```

### 6.6 Chatbot Gradio

```python
def launch_gradio_chatbot(
    merged_dir: str,
    system_prompt: str,
    share: bool = True
) -> None:
    pass
```

### 6.7 Déploiement API

```python
def prepare_vllm_server(
    merged_dir: str,
    port: int = 8000
) -> dict:
    pass
```

```python
def test_openai_compatible_api(
    api_url: str,
    model_name: str,
    test_prompts: list[str],
    system_prompt: str
) -> pd.DataFrame:
    pass
```

## 7. Installation

### Prérequis

- Python 3.10 ou version compatible avec les dépendances choisies.
- Git.
- Un environnement disposant des ressources GPU nécessaires pour l'entraînement.
- Un accès au modèle et au dataset utilisés dans le projet.

### Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd CustomerSupport-AI
```

### Créer un environnement virtuel

```bash
python -m venv venv
```

Activation sous Windows :

```bash
venv\Scripts\activate
```

Activation sous Linux / macOS :

```bash
source venv/bin/activate
```

### Installer les dépendances

```bash
pip install -r requirements.txt
```

## 8. Configuration

Créer un fichier `.env` à partir du fichier `.env.example`.

Exemple :

```env
MODEL_ID=
DATASET_NAME=
OUTPUT_DIR=./outputs
ADAPTER_DIR=./models/adapters
MERGED_MODEL_DIR=./models/merged
API_HOST=0.0.0.0
API_PORT=8000
```

Les identifiants et tokens éventuels doivent rester dans le fichier `.env` et ne doivent jamais être publiés sur GitHub.

## 9. Évaluation du modèle

L'évaluation consiste à comparer les réponses produites par :

1. Le modèle de base (Baseline).
2. Le modèle après fine-tuning QLoRA.

La métrique principale utilisée est **ROUGE-L**, qui mesure le chevauchement de la plus longue sous-séquence commune entre une réponse générée et une réponse de référence.

Les résultats seront exportés dans un fichier CSV afin de faciliter leur analyse et leur comparaison.

## 10. Déploiement

Après le fine-tuning et la fusion du modèle :

- Le modèle final est chargé dans vLLM.
- Le serveur expose une API compatible avec le format OpenAI.
- Les requêtes sont envoyées à l'API.
- Les réponses sont vérifiées avec Postman.
- Les performances sont mesurées à travers un benchmark.

## 11. Organisation de l'équipe

| Membre | Responsabilité |
|---|---|
| Safaa Chtaoui | Préparation des données et baseline |
| Ali Kamal | Fine-tuning QLoRA et évaluation |
| Ilyas Belhoussain | Fusion du modèle et interface Gradio |
| Miloud Rafya | Déploiement vLLM et tests API |

## 12. Gestion des branches Git

Chaque membre travaille sur sa propre branche :

| Branche | Responsable |
|---|---|
| `feat/data-baseline` | Safaa |
| `feat/qlora-eval` | Ali |
| `feat/merge-gradio` | Ilyas |
| `feat/vllm-api` | Miloud |

Exemple :

```bash
git checkout -b feat/qlora-eval
```

Après le développement :

```bash
git add .
git commit -m "feat: implement QLoRA training"
git push origin feat/qlora-eval
```

Les modifications sont ensuite intégrées dans la branche principale via une Pull Request.

## 13. Documentation

Le notebook `main.ipynb` constitue le support principal de documentation technique et expérimentale.

Il doit présenter :

- Les explications théoriques.
- Les étapes de préparation des données.
- Les expériences réalisées.
- Les paramètres du fine-tuning.
- Les résultats de l'évaluation.
- Les captures ou résultats des tests.
- Les conclusions du projet.

## 14. Résultat attendu

À la fin du projet, nous devons disposer de :

- Un dataset préparé et tokenisé.
- Un modèle fine-tuné avec QLoRA.
- Une comparaison entre baseline et modèle fine-tuné.
- Un modèle final fusionné au format BF16.
- Un chatbot fonctionnel avec Gradio.
- Une API de génération de réponses déployée avec vLLM.
- Une documentation technique complète.

---

**Projet : CustomerSupport AI**  
**Domaine : Intelligence artificielle / NLP / LLM**  
**Approche : Fine-Tuning QLoRA et déploiement d'un service IA**