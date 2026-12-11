"""Étape 7 et 8 : fusionner l'adaptateur LoRA et lancer le chatbot Gradio.

Le fichier contient 7 fonctions, dans l'ordre du projet :

  1. build_messages ......... prépare les messages envoyés au modèle
  2. generate_reply ......... génère une réponse
  3. clean_reply ............ empêche le modèle d'inventer des données client
  4. check_merged_model ..... vérifie les fichiers du modèle fusionné
  5. merge_and_export_model . fusionne l'adaptateur dans la base (étape 7)
  6. compare_models ......... compare avant / après fusion
  7. launch_gradio_chatbot .. interface de chat (étape 8)
"""

import gc
import re
from pathlib import Path

import pandas as pd

# Les 3 fichiers obligatoires dans un modèle fusionné.
FICHIERS_REQUIS = ["model.safetensors", "config.json", "tokenizer.json"]

# Réponse renvoyée quand le modèle invente un numéro.
REPONSE_SECURITE = (
    "I don't have access to your account details, so I cannot confirm that "
    "reference. Could you give me your order number?"
)


def build_messages(system_prompt, historique, message):
    """Construit la liste des messages : system + historique + nouveau message.

    Exemple de résultat :
        [
            {"role": "system",    "content": "You are NexaSupport..."},
            {"role": "user",      "content": "My order is late."},
            {"role": "assistant", "content": "Which order number?"},
            {"role": "user",      "content": "ORD-12345"},
        ]
    """
    messages = [{"role": "system", "content": system_prompt}]
    messages = messages + historique
    messages.append({"role": "user", "content": message})
    return messages


def generate_reply(model, tokenizer, messages, temperature=0.3, max_new_tokens=256):
    """Génère la réponse du modèle à partir d'une liste de messages.

    temperature = 0  ->  réponse toujours identique (utile pour comparer).
    """
    import torch

    # On transforme les messages en tokens compréhensibles par le modèle.
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)

    # Paramètres de génération.
    options = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        options["temperature"] = temperature

    with torch.no_grad():
        sortie = model.generate(
            inputs,
            pad_token_id=tokenizer.eos_token_id,
            **options,
        )

    # On garde seulement le texte généré (on coupe le prompt au début).
    texte = tokenizer.decode(sortie[0][inputs.shape[-1]:], skip_special_tokens=True)
    return texte.strip()


def clean_reply(reponse, texte_client):
    """Remplace la réponse si le modèle invente un numéro.

    Le modèle n'a pas accès à la base clients. Donc si la réponse contient un
    numéro de commande, de suivi ou de compte que le client n'a jamais écrit,
    c'est une donnée inventée : on renvoie une demande de clarification.
    """
    # Numéros du type ORD-12345, #1234 ou 123456789.
    numeros = re.findall(r"ORD-?\d+|#\d{4,}|\d{6,}", reponse)
    for numero in numeros:
        if numero not in texte_client:
            return REPONSE_SECURITE
    return reponse


def check_merged_model(merged_dir):
    """Vérifie que le dossier fusionné contient les 3 fichiers obligatoires.

    Lève une erreur si un fichier manque, sinon affiche la taille de chacun.
    """
    for nom in FICHIERS_REQUIS:
        fichier = Path(merged_dir) / nom
        if not fichier.exists():
            raise FileNotFoundError(f"Fichier manquant : {fichier}")
        taille_mo = fichier.stat().st_size / 1e6
        print(f"{nom:<22} {taille_mo:>9.1f} Mo")
    print("Modèle fusionné complet.")
    return True


def merge_and_export_model(model_id, adapter_path, merged_dir):
    """Fusionne l'adaptateur LoRA dans le modèle de base et sauvegarde le tout.

    Pourquoi recharger la base en BF16 ?
    Pendant l'entraînement, la base était quantifiée en 4 bits. On ne peut pas
    additionner des poids 4 bits avec un adaptateur BF16 : la fusion exige une
    base en BF16. On libère donc la mémoire GPU, puis on recharge la base.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # 1. L'adaptateur doit exister.
    if not (Path(adapter_path) / "adapter_config.json").exists():
        raise FileNotFoundError(f"Adaptateur introuvable : {adapter_path}")

    # 2. On libère la mémoire GPU du modèle 4 bits de l'entraînement.
    gc.collect()
    torch.cuda.empty_cache()

    # 3. On recharge la base en BF16, sans quantification.
    #    device_map="cpu" : la fusion est un simple calcul, pas besoin du GPU.
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
    )

    # 4. On charge l'adaptateur et on fusionne ses poids dans la base.
    #    Après merge_and_unload(), le modèle ne dépend plus de PEFT.
    modele = PeftModel.from_pretrained(base, adapter_path)
    modele = modele.merge_and_unload()
    modele.eval()

    # 5. On sauvegarde le modèle fusionné et son tokenizer.
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    modele.save_pretrained(merged_dir, safe_serialization=True)
    tokenizer.save_pretrained(merged_dir)

    # 6. On vérifie que les 3 fichiers sont bien là.
    check_merged_model(merged_dir)
    return merged_dir


def compare_models(model_id, adapter_path, merged_dir, questions, system_prompt):
    """Compare les réponses du modèle avec adaptateur et du modèle fusionné.

    On charge un seul modèle à la fois : deux Llama 3B en BF16 ne tiennent pas
    ensemble sur un GPU de 16 Go.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    # --- 1. Modèle de base + adaptateur ---
    base = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    avec_adapter = PeftModel.from_pretrained(base, adapter_path)

    reponses_avant = []
    for question in questions:
        messages = build_messages(system_prompt, [], question)
        reponses_avant.append(generate_reply(avec_adapter, tokenizer, messages, 0))

    # On libère la mémoire avant de charger le second modèle.
    del avec_adapter, base
    gc.collect()
    torch.cuda.empty_cache()

    # --- 2. Modèle fusionné, chargé sans PEFT ---
    fusionne = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )

    reponses_apres = []
    for question in questions:
        messages = build_messages(system_prompt, [], question)
        reponses_apres.append(generate_reply(fusionne, tokenizer, messages, 0))

    # --- 3. Tableau de comparaison ---
    return pd.DataFrame({
        "question": questions,
        "avec_adaptateur": reponses_avant,
        "fusionne": reponses_apres,
        "identique": [a == b for a, b in zip(reponses_avant, reponses_apres)],
    })


def launch_gradio_chatbot(merged_dir, system_prompt, share=True):
    """Lance l'interface Gradio du chatbot.

    Le modèle est chargé une seule fois, avant le lancement : le recharger à
    chaque message rendrait l'interface inutilisable.
    """
    import gradio as gr
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # On vérifie le modèle puis on le charge.
    check_merged_model(merged_dir)
    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    model = AutoModelForCausalLM.from_pretrained(
        merged_dir,
        dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    def repondre(message, historique, prompt, temperature, max_tokens):
        """Appelée à chaque message envoyé par l'utilisateur."""
        if not message.strip():
            return historique, historique, ""

        # 1. On construit la conversation complète.
        messages = build_messages(prompt, historique, message)

        # 2. On génère la réponse.
        reponse = generate_reply(model, tokenizer, messages, temperature, max_tokens)

        # 3. Garde-fou : on remplace la réponse si un numéro a été inventé.
        texte_client = " ".join([m["content"] for m in historique] + [message])
        reponse = clean_reply(reponse, texte_client)

        # 4. On ajoute le tour à l'historique.
        historique = historique + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": reponse},
        ]
        return historique, historique, ""

    def effacer():
        """Vide la conversation."""
        return [], [], ""

    with gr.Blocks(title="NexaSupport") as demo:
        gr.Markdown(
            "# NexaSupport\n"
            "Chatbot de support client, modèle fusionné en BF16."
        )

        # L'historique est gardé ici, en mémoire.
        historique = gr.State([])

        with gr.Row():
            with gr.Column(scale=3):
                chat = gr.Chatbot(label="Conversation", type="messages", height=450)
                message = gr.Textbox(label="Votre message", lines=2)
                with gr.Row():
                    envoyer = gr.Button("Envoyer", variant="primary")
                    vider = gr.Button("Nouvelle conversation")

            with gr.Column(scale=1):
                prompt = gr.Textbox(label="System prompt", value=system_prompt, lines=8)
                temperature = gr.Slider(0, 1, value=0.3, step=0.05, label="Température")
                max_tokens = gr.Slider(64, 512, value=256, step=32, label="Tokens maximum")

        entrees = [message, historique, prompt, temperature, max_tokens]
        sorties = [historique, chat, message]

        envoyer.click(repondre, inputs=entrees, outputs=sorties)
        message.submit(repondre, inputs=entrees, outputs=sorties)
        vider.click(effacer, outputs=sorties)

    demo.launch(share=share, server_name="0.0.0.0", server_port=7860)
