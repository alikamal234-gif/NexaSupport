# def train_qlora(base_model, tokenizer, dataset_splits: DatasetDict, output_dir: str, num_epochs: int = 2):
#     pass



import torch
from transformers import BitsAndBytesConfig, AutoModelForCausalLM
from peft import (
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training
)
from trl import SFTTrainer, SFTConfig


def train_qlora(
    base_model,
    tokenizer,
    dataset_splits,
    output_dir: str,
    num_epochs: int = 2
) -> tuple[PeftModel, str]:

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model)

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]
    )

    model = get_peft_model(base_model, lora_config)
    model.print_trainable_parameters()

    training_args = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit",
        bf16=True,
        max_length=512,
        completion_only_loss=True,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="epoch",
        logging_steps=10,
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset_splits["train"],
        eval_dataset=dataset_splits["validation"],
        processing_class=tokenizer
    )

    trainer.train()
    trainer.evaluate()

    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    base_model_id = base_model.config._name_or_path

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True
    )

    fresh_model = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        quantization_config=quantization_config,
        device_map="auto"
    )

    ft_model = PeftModel.from_pretrained(
        fresh_model,
        output_dir
    )

    return ft_model, output_dir