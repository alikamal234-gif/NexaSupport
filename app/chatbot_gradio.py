"""Interface Gradio du chatbot de support client.

Lancement :
    python app/chatbot_gradio.py

Par défaut le script charge le modèle fusionné depuis `outputs/merged_model/`.
On peut pointer ailleurs avec la variable d'environnement MODEL_PATH, par
exemple pour comparer avec le modèle de base :

    MODEL_PATH=meta-llama/Llama-3.2-3B-Instruct python app/chatbot_gradio.py
"""

import os
import sys
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# Permet d'importer src/ quand le script est lancé depuis n'importe où.
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from src.generation import generate_chat
from src.prompts import SYSTEM_PROMPT

MODEL_PATH = os.environ.get("MODEL_PATH", str(ROOT / "outputs" / "merged_model"))

# On charge le modèle une seule fois, au démarrage, et on le garde en mémoire.
# Le recharger à chaque message rendrait l'interface inutilisable.
print(f"Chargement du modèle depuis {MODEL_PATH} ...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
model.eval()
print("Modèle prêt.")


def repondre(message, historique, temperature, max_tokens):
    """Construit la conversation complète et renvoie la réponse du modèle.

    L'historique Gradio contient les tours précédents. On le préfixe avec le
    system prompt à chaque appel : c'est lui qui maintient le cadre du
    support client même après plusieurs échanges.
    """
    if not message.strip():
        return historique, ""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages += historique
    messages.append({"role": "user", "content": message})

    config = {
        "max_new_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": 0.9,
        "do_sample": temperature > 0,
        "repetition_penalty": 1.1,
    }

    reponse = generate_chat(model, tokenizer, messages, config)

    historique = historique + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": reponse},
    ]
    return historique, ""


def reinitialiser():
    """Vide la conversation."""
    return [], ""


EXEMPLES = [
    "I want to cancel my order {{Order Number}}, what should I do?",
    "How long does a refund take?",
    "My payment was declined twice, will I be charged twice?",
    "What is the status of my order?",
    "I have a problem.",
    "Can you tell me tomorrow's weather in Paris?",
]

with gr.Blocks(title="CustomerSupport AI") as demo:
    gr.Markdown(
        """
        # CustomerSupport AI
        Chatbot de support client fine-tuné avec QLoRA sur Llama-3.2-3B-Instruct.

        Il traite les commandes, remboursements, paiements, livraisons et
        réclamations. Il n'a **pas accès aux données clients** : pour toute
        demande personnelle, il vous demandera les informations nécessaires.
        """
    )

    with gr.Row():
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="Conversation",
                type="messages",
                height=460,
            )
            message = gr.Textbox(
                label="Votre message",
                placeholder="Écrivez votre demande...",
                lines=2,
            )
            with gr.Row():
                envoyer = gr.Button("Envoyer", variant="primary")
                effacer = gr.Button("Nouvelle conversation")

        with gr.Column(scale=1):
            gr.Markdown("### Paramètres de génération")
            temperature = gr.Slider(
                0.0, 1.0, value=0.3, step=0.05,
                label="Température",
                info="0 = réponses déterministes, 1 = plus variées",
            )
            max_tokens = gr.Slider(
                64, 512, value=256, step=32,
                label="Tokens maximum",
            )
            gr.Markdown(
                """
                ### Exemples
                Cliquez pour remplir le champ.
                """
            )
            gr.Examples(examples=[[e] for e in EXEMPLES], inputs=[message])

    envoyer.click(
        repondre,
        inputs=[message, chatbot, temperature, max_tokens],
        outputs=[chatbot, message],
    )
    message.submit(
        repondre,
        inputs=[message, chatbot, temperature, max_tokens],
        outputs=[chatbot, message],
    )
    effacer.click(reinitialiser, outputs=[chatbot, message])


if __name__ == "__main__":
    # share=True ouvre un tunnel public : pratique depuis Vast.ai pour la
    # démonstration, à désactiver si l'instance est déjà exposée.
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
