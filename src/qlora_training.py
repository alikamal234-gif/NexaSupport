"""Entraînement QLoRA et comparaison du modèle de base avec son adaptateur."""

import json
from contextlib import nullcontext
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from .data_and_baseline import (
    MAX_LENGTH,
    SEED,
    generate_response,
    generation_parameters,
    require_bf16_cuda,
)

LORA_SETTINGS = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}

SFT_SETTINGS = {
    "per_device_train_batch_size": 4,
    "per_device_eval_batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "optim": "paged_adamw_8bit",
    "bf16": True,
    "max_length": MAX_LENGTH,
    "completion_only_loss": True,
    "eval_strategy": "steps",
    "eval_steps": 50,
    "save_strategy": "epoch",
    "logging_steps": 10,
    "logging_first_step": True,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "seed": SEED,
    "report_to": "none",
}


def train_qlora(
    base_model, tokenizer, dataset_splits: DatasetDict, output_dir: str, num_epochs: int = 1
) -> tuple[PeftModel, str]:
    """Entraîne LoRA, écrit les métriques et recharge l'adaptateur sur le même modèle de base."""
    require_bf16_cuda()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    training_args = SFTConfig(output_dir=output_dir, num_train_epochs=num_epochs, **SFT_SETTINGS)
    original_use_cache = base_model.config.use_cache
    base_model = prepare_model_for_kbit_training(
        base_model, gradient_checkpointing_kwargs=SFT_SETTINGS["gradient_checkpointing_kwargs"]
    )
    model = get_peft_model(base_model, LoraConfig(**LORA_SETTINGS))
    base_model.config.use_cache = False
    try:
        model.print_trainable_parameters()
        trainable, total = model.get_nb_trainable_parameters()
        trainer = SFTTrainer(
            model=model,
            args=training_args,
            train_dataset=dataset_splits["train"],
            eval_dataset=dataset_splits["validation"],
            processing_class=tokenizer,
        )
        trainer.train()
        trainer.evaluate()
        trainer.save_model()

        metrics = {
            "trainable_parameters": trainable,
            "total_parameters": total,
            "trainable_ratio": trainable / total,
            "log_history": trainer.state.log_history,
        }
        (Path(output_dir) / "training_metrics.json").write_text(
            json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        model.unload()
        base_model.gradient_checkpointing_disable()
        base_model.config.use_cache = original_use_cache

    return PeftModel.from_pretrained(base_model, output_dir, is_trainable=False).eval(), output_dir


def evaluate_rouge_l(
    base_model, ft_model, tokenizer, test_dataset: Dataset, system_prompt: str,
    csv_path: str, n_samples: int = 40
) -> pd.DataFrame:
    """Compare les F1 ROUGE-L sur un échantillon test fixe et écrit les résultats en CSV."""
    from rouge_score import rouge_scorer

    if n_samples < 1 or not len(test_dataset):
        raise ValueError("L'évaluation requiert un jeu de test et un nombre d'exemples non nuls.")

    samples = test_dataset.shuffle(seed=SEED).select(range(min(n_samples, len(test_dataset))))
    parameters = generation_parameters(base_model, tokenizer)
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    shared_base = isinstance(ft_model, PeftModel) and ft_model.get_base_model() is base_model
    base_model.eval()
    ft_model.eval()

    results = []
    for row in samples:
        question, reference = row["instruction"], row["response"]
        with ft_model.disable_adapter() if shared_base else nullcontext():
            base_response = generate_response(base_model, tokenizer, question, system_prompt, parameters)
        ft_response = generate_response(ft_model, tokenizer, question, system_prompt, parameters)
        base_score = scorer.score(reference, base_response)["rougeL"].fmeasure
        ft_score = scorer.score(reference, ft_response)["rougeL"].fmeasure
        results.append({
            "question": question,
            "reference": reference,
            "response_base": base_response,
            "response_ft": ft_response,
            "rougeL_base": base_score,
            "rougeL_ft": ft_score,
            "delta_rougeL": ft_score - base_score,
        })

    frame = pd.DataFrame(results)
    csv_file = Path(csv_path)
    csv_file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(csv_file, index=False, encoding="utf-8")
    return frame
