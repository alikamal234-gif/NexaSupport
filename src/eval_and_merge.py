"""Etape 7 et 8 : fusion de l'adaptateur LoRA et interface Gradio."""

import gc
import re
from pathlib import Path

import pandas as pd

FICHIERS = ["model.safetensors", "config.json", "tokenizer.json"]

REPONSE_SECURITE = (
    "I don't have access to your account, so I can't confirm that reference. "
    "Could you give me your order number?"
)


def check_merged_model(merged_dir):
    """Verifie que les 3 fichiers du modele fusionne sont la."""
    for nom in FICHIERS:
        fichier = Path(merged_dir) / nom
        if not fichier.exists():
            raise FileNotFoundError(f"Fichier manquant : {fichier}")
        print(nom, round(fichier.stat().st_size / 1e6, 1), "Mo")
    return True


def generate(model, tokenizer, system_prompt, history, message, temperature=0.3, max_tokens=256):
    """Genere la reponse du modele pour un nouveau message."""
    import torch

    messages = [{"role": "system", "content": system_prompt}] + history
    messages.append({"role": "user", "content": message})

    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)

    params = {"max_new_tokens": max_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        params["temperature"] = temperature

    with torch.no_grad():
        sortie = model.generate(inputs, pad_token_id=tokenizer.eos_token_id, **params)

    # on coupe le prompt pour ne garder que le texte genere
    texte = tokenizer.decode(sortie[0][inputs.shape[-1]:], skip_special_tokens=True)
    return texte.strip()


def clean_reply(reponse, texte_client):
    """Remplace la reponse si le modele invente un numero de commande ou de compte."""
    numeros = re.findall(r"ORD-?\d+|#\d{4,}|\d{6,}", reponse)
    for numero in numeros:
        if numero not in texte_client:
            return REPONSE_SECURITE
    return reponse


def merge_and_export_model(model_id, adapter_path, merged_dir):
    """Fusionne l'adaptateur dans la base et sauvegarde le modele autonome."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not (Path(adapter_path) / "adapter_config.json").exists():
        raise FileNotFoundError(f"Adaptateur introuvable : {adapter_path}")

    # la VRAM du modele 4-bit de l'entrainement doit etre liberee avant
    gc.collect()
    torch.cuda.empty_cache()

    # base rechargee en BF16 sans quantification : on ne fusionne pas du 4-bit
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cpu"
    )

    modele = PeftModel.from_pretrained(base, adapter_path).merge_and_unload()
    modele.eval()

    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    modele.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    check_merged_model(merged_dir)
    return merged_dir


def compare_models(model_id, adapter_path, merged_dir, questions, system_prompt):
    """Compare les reponses du modele avec adaptateur et du modele fusionne."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # premier passage : base + adaptateur
    base = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    avec_adapter = PeftModel.from_pretrained(base, adapter_path)
    avant = [generate(avec_adapter, tokenizer, system_prompt, [], q, 0) for q in questions]

    # deux modeles 3B ne tiennent pas ensemble sur le GPU, on libere avant
    del avec_adapter, base
    gc.collect()
    torch.cuda.empty_cache()

    # second passage : le modele fusionne, charge sans PEFT
    fusionne = AutoModelForCausalLM.from_pretrained(
        merged_dir, dtype=torch.bfloat16, device_map="auto"
    )
    apres = [generate(fusionne, tokenizer, system_prompt, [], q, 0) for q in questions]

    return pd.DataFrame({
        "question": questions,
        "avec_adaptateur": avant,
        "fusionne": apres,
        "identique": [a == b for a, b in zip(avant, apres)],
    })


def launch_gradio_chatbot(merged_dir, system_prompt, share=True):
    """Lance l'interface de chat Gradio sur le modele fusionne."""
    import gradio as gr
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    check_merged_model(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    model = AutoModelForCausalLM.from_pretrained(
        merged_dir, dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()

    def repondre(message, historique, prompt, temperature, max_tokens):
        if not message.strip():
            return historique, historique, ""

        reponse = generate(model, tokenizer, prompt, historique, message, temperature, max_tokens)

        # garde-fou : un numero que le client n'a pas donne est une invention
        texte_client = " ".join([m["content"] for m in historique] + [message])
        reponse = clean_reply(reponse, texte_client)

        historique = historique + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reponse},
        ]
        return historique, historique, ""

    def effacer():
        return [], [], ""

    with gr.Blocks(title="NexaSupport") as demo:
        gr.Markdown("## NexaSupport\nChatbot de support client.")
        historique = gr.State([])

        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(type="messages", height=450, label="Conversation")
                message = gr.Textbox(label="Votre message", lines=2)
                with gr.Row():
                    envoyer = gr.Button("Envoyer", variant="primary")
                    vider = gr.Button("Nouvelle conversation")

            with gr.Column(scale=1):
                prompt = gr.Textbox(label="System prompt", value=system_prompt, lines=8)
                temperature = gr.Slider(0, 1, value=0.3, step=0.05, label="Temperature")
                max_tokens = gr.Slider(64, 512, value=256, step=32, label="Max tokens")

        entrees = [message, historique, prompt, temperature, max_tokens]
        sorties = [historique, chat, message]

        envoyer.click(repondre, entrees, sorties)
        message.submit(repondre, entrees, sorties)
        vider.click(effacer, outputs=sorties)

    demo.launch(share=share, server_name="0.0.0.0", server_port=7860)
