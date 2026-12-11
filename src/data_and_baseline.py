"""Exploration de Bitext, préparation des conversations et baseline Llama."""

import json
import re
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

DATASET_NAME = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"
MODEL_ID = "meta-llama/Llama-3.2-3B-Instruct"
MAX_LENGTH = 512
SEED = 42
BASELINE_PATH = Path("outputs/evaluations/baseline_results.json")
PLACEHOLDER_PATTERN = re.compile(r"\{\{.*?\}\}", re.DOTALL)
TEXT_COLUMNS = ["instruction", "response"]

SYSTEM_PROMPT = """We are NexaSupport, a professional customer support assistant.
Help customers with orders, accounts, payments, refunds, invoices, shipping,
delivery, and subscriptions.

Be polite, clear, and concise.
Never invent customer information, order details, or company policies.
Preserve business placeholders exactly as provided.
Ask for clarification when necessary.
Never claim to have performed an action unless it has actually been performed.
"""

BASELINE_PROMPTS = [
    "I cannot connect to the company Wi-Fi. What should I do?",
    "My computer is running very slowly. How can I fix it?",
    "My printer is connected but it is not printing.",
    "I forgot my Windows password. How can I recover access?",
    "What is the difference between RAM and storage?",
]


def explore_data(dataset_name: str) -> dict:
    """Reprend les statistiques du notebook d’exploration."""
    df = load_dataset(dataset_name, split="train").to_pandas()

    placeholders = {}
    for column in TEXT_COLUMNS:
        found = set()
        for value in df[column].dropna():
            found.update(PLACEHOLDER_PATTERN.findall(value))
        placeholders[column] = sorted(found)

    lengths = pd.DataFrame({
        "instruction": df["instruction"].str.len(),
        "response": df["response"].str.len(),
    })
    return {
        "overview": pd.Series({
            "lignes": len(df),
            "colonnes": len(df.columns),
            "lignes dupliquées": df.duplicated().sum(),
            "instructions dupliquées": df["instruction"].duplicated().sum(),
        }),
        "columns": pd.DataFrame({
            "type pandas": df.dtypes,
            "valeurs manquantes": df.isna().sum(),
            "valeurs vides": df.eq("").sum(),
            "valeurs distinctes": df.nunique(),
        }),
        "distributions": {
            "category": df["category"].value_counts(),
            "intent": df["intent"].value_counts(),
            "flags": df["flags"].value_counts(),
        },
        "lengths": lengths.describe(),
        "placeholders": placeholders,
        "intents_by_category": df.groupby("category")["intent"].nunique(),
    }


def load_and_clean_data(dataset_name: str, system_prompt: str) -> Dataset:
    """Nettoie les textes et prépare les messages system, user et assistant."""
    df = load_dataset(dataset_name, split="train").to_pandas()
    for column in TEXT_COLUMNS:
        df[column] = df[column].str.strip()
    df = df.dropna(subset=TEXT_COLUMNS)
    df = df.loc[df["instruction"].ne("") & df["response"].ne("")].copy()

    df["prompt"] = df["instruction"]
    df["completion"] = df["response"]
    df["messages"] = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": completion},
        ]
        for prompt, completion in zip(df["prompt"], df["completion"])
    ]
    return Dataset.from_pandas(df, preserve_index=False)


def tokenize_and_split(
    dataset: Dataset, model_id: str, max_length: int = MAX_LENGTH, seed: int = SEED
) -> tuple[DatasetDict, AutoTokenizer]:
    """Applique les deux splits groupés et masque les labels avant la réponse."""
    if max_length < 2:
        raise ValueError("max_length doit permettre de conserver le prompt et des tokens de réponse.")

    df = dataset.to_pandas()

    # 90 % train + validation / 10 % test.
    split_1 = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=seed)
    train_val_idx, test_idx = next(split_1.split(df, groups=df["prompt"]))
    train_val = df.iloc[train_val_idx]

    # Dans les 90 % restants, 1/9 pour la validation.
    split_2 = GroupShuffleSplit(n_splits=1, test_size=1 / 9, random_state=seed)
    train_idx, val_idx = next(split_2.split(train_val, groups=train_val["prompt"]))
    splits = DatasetDict({
        "train": Dataset.from_pandas(train_val.iloc[train_idx], preserve_index=False),
        "validation": Dataset.from_pandas(train_val.iloc[val_idx], preserve_index=False),
        "test": Dataset.from_pandas(df.iloc[test_idx], preserve_index=False),
    })

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def tokenize_example(example):
        formatted_text = tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False
        )
        tokens = tokenizer(formatted_text, truncation=False, add_special_tokens=False, verbose=False)
        input_ids = tokens["input_ids"][:max_length]

        assistant_header = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        assistant_start = formatted_text.index(assistant_header) + len(assistant_header)
        prompt_tokens = tokenizer(formatted_text[:assistant_start], add_special_tokens=False)["input_ids"]
        prompt_length = len(prompt_tokens)
        if prompt_length >= len(input_ids):
            raise ValueError("Augmentez max_length pour conserver des tokens de la réponse assistant.")

        labels = input_ids.copy()
        labels[:prompt_length] = [-100] * prompt_length

        return {
            "input_ids": input_ids,
            "attention_mask": tokens["attention_mask"][:max_length],
            "labels": labels,
            "completion_mask": [int(label != -100) for label in labels],
            "sequence_length": len(tokens["input_ids"]),
        }

    return splits.map(tokenize_example, desc="Tokenisation des conversations"), tokenizer


def require_bf16_cuda() -> None:
    """Vérifie le support CUDA BF16 natif requis par cette expérience."""
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("La configuration NF4/BF16 requiert un GPU CUDA avec support BF16 natif.")


def generation_parameters(model, tokenizer, max_new_tokens: int = 256) -> dict:
    """Paramètres communs à la baseline et à la comparaison sur le test."""
    return {
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "num_beams": 1,
        "pad_token_id": tokenizer.eos_token_id,
        "eos_token_id": model.generation_config.eos_token_id,
    }


def generate_response(model, tokenizer, question: str, system_prompt: str, parameters: dict) -> str:
    """Génère la réponse assistant avec les paramètres fixes du test."""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    model.eval()
    with torch.no_grad():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **parameters,
        )

    response = tokenizer.decode(
        output[0][inputs["input_ids"].shape[-1]:],
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    return response.strip()


def load_model_and_baseline(
    model_id: str, test_prompts: list[str], system_prompt: str, max_new_tokens: int = 256
) -> tuple[AutoModelForCausalLM, list[dict]]:
    """Charge Llama en NF4/BF16 et sauvegarde prompts, réponses et réglages en JSON."""
    require_bf16_cuda()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto", dtype=torch.bfloat16
    )

    parameters = generation_parameters(model, tokenizer, max_new_tokens)
    baseline_results = []
    for prompt in test_prompts:
        response = generate_response(model, tokenizer, prompt, system_prompt, parameters)
        baseline_results.append({"prompt": prompt, "response": response})

    baseline_data = {
        "model_id": model_id,
        "system_prompt": system_prompt,
        "generation_parameters": parameters,
        "results": baseline_results,
    }
    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BASELINE_PATH.open("w", encoding="utf-8") as file:
        json.dump(baseline_data, file, indent=4, ensure_ascii=False)

    return model, baseline_results
