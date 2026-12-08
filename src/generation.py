"""Chargement du modèle et génération de réponses.

Ce module est utilisé à deux endroits :
  - dans le notebook d'évaluation, pour générer les réponses de la baseline
    puis celles du modèle fine-tuné avec exactement les mêmes paramètres ;
  - dans l'application Gradio, pour répondre aux messages de l'utilisateur.

L'idée est de n'avoir qu'un seul code de génération, sinon les réponses
"avant" et "après" ne sont plus comparables.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .prompts import build_messages

DEFAULT_MODEL = "meta-llama/Llama-3.2-3B-Instruct"

# Paramètres de génération figés. On les garde identiques pour la baseline et
# pour le modèle fine-tuné, sinon la comparaison ne veut rien dire.
# temperature=0.3 : on veut des réponses stables et factuelles, pas créatives.
GENERATION_CONFIG = {
    "max_new_tokens": 256,
    "temperature": 0.3,
    "top_p": 0.9,
    "do_sample": True,
    "repetition_penalty": 1.1,
}


def load_model(model_name_or_path=DEFAULT_MODEL, adapter_path=None):
    """Charge le tokenizer et le modèle en bfloat16 sur le GPU.

    Si `adapter_path` est fourni, on charge l'adaptateur LoRA par-dessus le
    modèle de base. C'est ce qu'on fait pour l'évaluation après fine-tuning.
    Si on laisse `adapter_path=None`, on obtient la baseline.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

    if adapter_path is not None:
        # Import local : PEFT n'est utile que si on charge un adaptateur.
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)

    model.eval()
    return model, tokenizer


def generate_chat(model, tokenizer, messages, generation_config=None):
    """Génère la réponse suivante à partir d'une conversation complète.

    `messages` est une liste de dicts {"role": ..., "content": ...} qui contient
    déjà le system prompt et l'historique. On applique le chat template, on
    génère, puis on coupe le prompt pour ne garder que la partie générée.
    """
    config = generation_config or GENERATION_CONFIG

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            inputs,
            pad_token_id=tokenizer.pad_token_id,
            **config,
        )

    # output_ids contient le prompt suivi de la réponse : on retire le prompt.
    generated_ids = output_ids[0][inputs.shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True).strip()


def generate_reply(model, tokenizer, instruction, generation_config=None):
    """Génère une réponse à une demande client isolée (sans historique).

    Utilisé dans les notebooks d'évaluation, où chaque question est posée
    indépendamment pour rester comparable d'un modèle à l'autre.
    """
    return generate_chat(
        model,
        tokenizer,
        build_messages(instruction),
        generation_config,
    )
