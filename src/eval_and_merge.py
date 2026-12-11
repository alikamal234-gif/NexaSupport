"""Étapes 7 et 8 : fusion BF16 de l'adaptateur QLoRA et interface Gradio.

Le module remplit deux rôles :

1. ``merge_and_export_model`` fige l'adaptateur LoRA dans une copie BF16 du
   modèle de base, puis ``compare_adapter_and_merged`` vérifie que le modèle
   autonome répond comme la version « base + adaptateur ».
2. ``launch_gradio_chatbot`` expose le modèle fusionné derrière une interface
   conversationnelle, avec historique multi-tours, system prompt et réglages
   de génération.

Les dépendances lourdes (``torch``, ``transformers``, ``peft``, ``gradio``)
sont importées *dans* les fonctions. Le module reste ainsi importable sans GPU
ni CUDA, ce qui permet de rejouer les tests de logique conversationnelle et de
garde-fous sur une machine quelconque.
"""

from __future__ import annotations

import gc
import json
import re
from pathlib import Path

import pandas as pd

__all__ = [
    "GRADIO_TEST_SCENARIOS",
    "MERGED_REQUIRED_FILES",
    "apply_guardrails",
    "build_chat_messages",
    "chat_turn",
    "compare_adapter_and_merged",
    "conversation_text",
    "export_merge_report",
    "find_unbacked_identifiers",
    "free_gpu_memory",
    "generate_chat_reply",
    "launch_gradio_chatbot",
    "merge_and_export_model",
    "record_turn",
    "run_chat_scenarios",
    "truncate_history",
    "verify_merged_directory",
]

# Fichiers qu'un modèle fusionné exploitable doit contenir. `tokenizer.json`
# est exigé explicitement : sans lui, le rechargement retombe sur le tokenizer
# lent et le chat template peut changer d'un run à l'autre.
MERGED_REQUIRED_FILES = ("model.safetensors", "config.json", "tokenizer.json")

MERGE_COMPARISON_CSV = Path("outputs/evaluations/merge_comparison.csv")
GRADIO_SCENARIOS_CSV = Path("outputs/evaluations/gradio_scenarios.csv")

DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_NEW_TOKENS = 256
DEFAULT_MAX_HISTORY_TURNS = 6

# --- Garde-fous -------------------------------------------------------------
#
# Le modèle n'a aucun accès à la base clients : tout numéro de commande, de
# suivi, de compte, e-mail ou téléphone qu'il produirait sans que le client
# l'ait fourni est une donnée privée inventée. On le détecte après génération
# plutôt que de compter uniquement sur le system prompt : un 3B fine-tuné sur
# Bitext reproduit volontiers le format « ORD-000123 » vu à l'entraînement.

IDENTIFIER_PATTERNS = (
    re.compile(r"\b(?:ORD|ORDER|CMD|CUST|ACC|INV|TKT|REF)[-\s]?#?\d{3,}\b", re.IGNORECASE),
    re.compile(r"#\d{4,}"),
    re.compile(r"\b\d{6,}\b"),
    re.compile(r"[\w.+-]+@[\w-]+\.[A-Za-z]{2,}"),
    # 9 chiffres minimum : évite de confondre un délai ou un montant avec un
    # numéro de téléphone.
    re.compile(r"\+?\d(?:[\d ().-]*\d){8,}"),
)

ACTION_CLAIM_PATTERN = re.compile(
    r"\b(?:I(?:'ve|’ve| have)|we(?:'ve|’ve| have))\s+(?:just\s+|already\s+)?"
    r"(?:cancell?ed|refunded|processed|approved|updated|changed|escalated"
    r"|shipped|replaced|closed|issued)\b",
    re.IGNORECASE,
)

IDENTIFIER_FALLBACK = (
    "I don't have access to your account or order details, so I can't confirm "
    "that reference. Could you share the order number exactly as it appears in "
    "your confirmation email? I'll then point you to the right procedure."
)

ACTION_CORRECTION = (
    "Please note I can only guide you through the process: no change has been "
    "applied to your account from this conversation."
)


# --- Historique conversationnel --------------------------------------------


def build_chat_messages(
    history: list[dict], user_message: str, system_prompt: str
) -> list[dict]:
    """Assemble les messages envoyés au modèle : system + historique + tour courant.

    Le system prompt est replacé en tête à *chaque* appel : c'est lui qui
    maintient le cadre du support client au fil des tours, même si le client
    change de sujet.
    """
    messages = [{"role": "system", "content": system_prompt.strip()}]
    messages.extend(
        {"role": turn["role"], "content": turn["content"]} for turn in history
    )
    messages.append({"role": "user", "content": user_message.strip()})
    return messages


def record_turn(
    history: list[dict], user_message: str, assistant_message: str
) -> list[dict]:
    """Renvoie un historique augmenté du tour, sans muter la liste d'origine.

    L'absence de mutation est ce qui permet à Gradio de comparer l'état
    précédent et l'état suivant sans effet de bord.
    """
    return [
        *history,
        {"role": "user", "content": user_message},
        {"role": "assistant", "content": assistant_message},
    ]


def truncate_history(
    history: list[dict], max_turns: int = DEFAULT_MAX_HISTORY_TURNS
) -> list[dict]:
    """Ne conserve que les ``max_turns`` derniers tours.

    L'entraînement s'est fait sur des conversations de 512 tokens : au-delà de
    quelques tours, le contexte dépasse largement ce que le modèle a appris à
    gérer et la qualité chute. On borne donc l'historique envoyé au modèle,
    sans rien retirer de ce qui est affiché à l'utilisateur.
    """
    if max_turns < 1:
        raise ValueError("max_turns doit valoir au moins 1.")
    return history[-2 * max_turns :]


def conversation_text(history: list[dict], user_message: str = "") -> str:
    """Concatène tout ce que le client a écrit : référence des garde-fous."""
    parts = [turn["content"] for turn in history if turn.get("role") == "user"]
    if user_message.strip():
        parts.append(user_message)
    return "\n".join(parts)


# --- Garde-fous -------------------------------------------------------------


def _normalise_identifier(value: str) -> str:
    """Réduit un identifiant à une forme comparable (minuscules, sans séparateurs).

    ``ORD-12345``, ``ord 12345`` et ``ORD12345`` désignent le même identifiant :
    on compare donc les formes normalisées, pas les chaînes brutes.
    """
    return re.sub(r"[^a-z0-9@.]", "", value.lower())


def find_unbacked_identifiers(response: str, context: str) -> list[str]:
    """Liste les identifiants cités par le modèle mais jamais fournis par le client.

    Un identifiant est « adossé » dès qu'il apparaît dans un message de
    l'utilisateur. Tout le reste est une donnée privée inventée.

    Le filtre est volontairement large : un faux positif coûte une question de
    clarification, un faux négatif coûte une hallucination de compte client.
    """
    reference = _normalise_identifier(context)
    unbacked: list[str] = []
    for pattern in IDENTIFIER_PATTERNS:
        for match in pattern.finditer(response):
            value = match.group(0).strip()
            if _normalise_identifier(value) in reference:
                continue
            if value not in unbacked:
                unbacked.append(value)
    return unbacked


def apply_guardrails(response: str, context: str) -> tuple[str, list[str]]:
    """Applique les garde-fous à une réponse générée.

    Deux règles :

    * identifiant non adossé → la réponse est remplacée par une demande de
      clarification (bloquant) ;
    * affirmation d'une action réalisée → une phrase de correction est ajoutée
      en fin de réponse (non bloquant : le contenu reste utile).

    Returns:
        Le couple ``(réponse_sûre, violations)``. ``violations`` est vide quand
        la réponse est passée telle quelle.
    """
    if not response.strip():
        return response, []

    violations: list[str] = []
    unbacked = find_unbacked_identifiers(response, context)
    if unbacked:
        violations.append("hallucinated_identifier:" + ",".join(unbacked))
        # Inutile de conserver une réponse dont les données sont fausses.
        return IDENTIFIER_FALLBACK, violations

    if ACTION_CLAIM_PATTERN.search(response):
        violations.append("unperformed_action")
        return f"{response.rstrip()}\n\n{ACTION_CORRECTION}", violations

    return response, violations


# --- Génération -------------------------------------------------------------


def generate_chat_reply(
    model,
    tokenizer,
    messages: list[dict],
    temperature: float = DEFAULT_TEMPERATURE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
) -> str:
    """Génère la réponse assistant d'une conversation complète.

    ``temperature = 0`` bascule en décodage glouton (réponses reproductibles),
    ce qui sert aussi à la comparaison stricte avant/après fusion.
    """
    import torch

    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    ).to(model.device)

    sampling = float(temperature) > 0
    parameters = {
        "max_new_tokens": int(max_new_tokens),
        "do_sample": sampling,
        "top_p": 0.9,
        "repetition_penalty": 1.1,
        "pad_token_id": (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        ),
        "eos_token_id": model.generation_config.eos_token_id,
    }
    if sampling:
        # `temperature` n'a de sens qu'en échantillonnage ; la passer avec
        # do_sample=False déclenche un avertissement inutile.
        parameters["temperature"] = max(float(temperature), 1e-5)

    model.eval()
    with torch.no_grad():
        output = model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            **parameters,
        )

    generated = output[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(
        generated, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()


def chat_turn(
    model,
    tokenizer,
    history: list[dict],
    user_message: str,
    system_prompt: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
) -> tuple[list[dict], str, list[str]]:
    """Exécute un tour complet : historique borné, génération, garde-fous.

    C'est le seul chemin d'exécution conversationnel du projet : l'interface
    Gradio et le script de recette l'appellent tous les deux, donc les tests
    hors interface valident réellement ce que voit l'utilisateur.

    Returns:
        ``(nouvel_historique, réponse_sûre, violations)``.
    """
    if not user_message.strip():
        return history, "", []

    trimmed = truncate_history(history, max_history_turns)
    messages = build_chat_messages(trimmed, user_message, system_prompt)
    raw = generate_chat_reply(model, tokenizer, messages, temperature, max_new_tokens)
    safe, violations = apply_guardrails(
        raw, conversation_text(trimmed, user_message)
    )
    return record_turn(history, user_message.strip(), safe), safe, violations


# --- Étape 7 : fusion -------------------------------------------------------


def free_gpu_memory() -> None:
    """Rend la VRAM à CUDA avant de recharger un modèle.

    La base 4-bit de l'entraînement occupe encore le GPU au moment de la
    fusion : sans ce nettoyage, le rechargement en BF16 (~6 Go pour un 3B)
    provoque une OOM alors que la mémoire est en réalité libérable.
    """
    gc.collect()
    try:
        import torch
    except ImportError:  # environnement sans torch : rien à libérer
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def verify_merged_directory(merged_dir: str | Path) -> dict[str, int]:
    """Contrôle qu'un dossier fusionné contient bien les fichiers attendus.

    Vérifie aussi l'absence de ``adapter_config.json`` : sa présence signale
    qu'on pointe par erreur sur le dossier de l'adaptateur, pas sur un modèle
    autonome.

    Returns:
        La taille en octets de chaque fichier requis.

    Raises:
        FileNotFoundError: dossier absent ou fichier requis manquant.
        ValueError: le dossier contient encore un adaptateur PEFT.
    """
    path = Path(merged_dir)
    if not path.is_dir():
        raise FileNotFoundError(f"Dossier fusionné introuvable : {path}")

    missing = [name for name in MERGED_REQUIRED_FILES if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Fichiers manquants dans {path} : {', '.join(missing)}"
        )

    if (path / "adapter_config.json").is_file():
        raise ValueError(
            f"{path} contient un adapter_config.json : c'est un adaptateur PEFT, "
            "pas un modèle fusionné."
        )

    return {name: (path / name).stat().st_size for name in MERGED_REQUIRED_FILES}


def merge_and_export_model(model_id: str, adapter_path: str, merged_dir: str) -> str:
    """Fusionne l'adaptateur PEFT dans une base BF16 non quantifiée et l'exporte.

    Déroulé :

    1. libérer la VRAM occupée par le modèle 4-bit de l'entraînement ;
    2. recharger la base en BF16 **sans quantification** — la fusion est
       impossible sur des poids NF4, car ``W + (alpha/r)·B·A`` exige une base
       au même dtype que l'adaptateur ;
    3. charger l'adaptateur et appeler ``merge_and_unload()`` ;
    4. sauvegarder le modèle fusionné et le tokenizer, puis vérifier les
       fichiers produits.

    La fusion se fait sur CPU : c'est une addition de tenseurs, elle n'a pas
    besoin du GPU, et le CPU évite de saturer la VRAM de l'instance.

    Args:
        model_id: identifiant Hugging Face du modèle de base.
        adapter_path: dossier de l'adaptateur LoRA sauvegardé à l'étape 6.
        merged_dir: dossier de destination du modèle autonome.

    Returns:
        Le chemin du dossier fusionné.

    Raises:
        FileNotFoundError: adaptateur introuvable ou export incomplet.
        ValueError: le dtype fusionné n'a pas pu être ramené en BF16.
    """
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    adapter_dir = Path(adapter_path)
    if not (adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"Adaptateur PEFT introuvable dans {adapter_dir} "
            "(adapter_config.json absent)."
        )

    merged_path = Path(merged_dir)
    merged_path.mkdir(parents=True, exist_ok=True)

    free_gpu_memory()

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
    )

    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    merged_model = peft_model.merge_and_unload()
    merged_model.eval()

    merged_dtype = next(merged_model.parameters()).dtype
    if merged_dtype != torch.bfloat16:
        # Certaines versions de PEFT fusionnent en fp32. Sans ce retour en
        # BF16, l'export pèserait le double (~12 Go au lieu de ~6 Go).
        merged_model = merged_model.to(torch.bfloat16)
        if next(merged_model.parameters()).dtype != torch.bfloat16:
            raise ValueError(
                f"La fusion n'a pas pu être ramenée en BF16 (dtype={merged_dtype})."
            )

    merged_model.save_pretrained(str(merged_path), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_path))

    del peft_model, merged_model, base_model
    free_gpu_memory()

    verify_merged_directory(merged_path)
    return str(merged_path)


def compare_adapter_and_merged(
    model_id: str,
    adapter_path: str,
    merged_dir: str,
    prompts: list[str],
    system_prompt: str,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    csv_path: str | Path | None = MERGE_COMPARISON_CSV,
) -> pd.DataFrame:
    """Compare le modèle fusionné au couple « base + adaptateur ».

    Le modèle fusionné est rechargé **uniquement depuis son dossier**, sans
    PEFT : si la fusion a échoué, l'écart de réponses le révèle immédiatement.

    Le décodage est glouton (``do_sample=False``, via
    ``generation_parameters``) pour que la comparaison soit reproductible : en
    échantillonnage, deux appels diffèrent même sans bug de fusion.

    Les deux modèles ne résident jamais ensemble sur le GPU : deux Llama 3B en
    BF16 ne tiennent pas sur une carte de 16 Go.

    Returns:
        Un DataFrame avec, par question, les deux réponses, leur similarité
        ROUGE-L et un booléen d'égalité stricte.
    """
    import torch
    from peft import PeftModel
    from rouge_score import rouge_scorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .data_and_baseline import generate_response, generation_parameters

    if not prompts:
        raise ValueError("La comparaison requiert au moins une question.")

    verify_merged_directory(merged_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 1. Base + adaptateur.
    base_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="auto"
    )
    with_adapter = PeftModel.from_pretrained(base_model, str(adapter_path)).eval()
    parameters = generation_parameters(with_adapter, tokenizer, max_new_tokens)
    adapter_responses = [
        generate_response(with_adapter, tokenizer, prompt, system_prompt, parameters)
        for prompt in prompts
    ]
    del with_adapter, base_model
    free_gpu_memory()

    # 2. Modèle fusionné seul, sans PEFT.
    merged_model = AutoModelForCausalLM.from_pretrained(
        merged_dir, dtype=torch.bfloat16, device_map="auto"
    ).eval()
    merged_responses = [
        generate_response(merged_model, tokenizer, prompt, system_prompt, parameters)
        for prompt in prompts
    ]

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rows = []
    for prompt, before, after in zip(prompts, adapter_responses, merged_responses):
        rows.append(
            {
                "prompt": prompt,
                "response_adapter": before,
                "response_merged": after,
                "rougeL_similarity": scorer.score(before, after)["rougeL"].fmeasure,
                "identical": before.strip() == after.strip(),
            }
        )

    frame = pd.DataFrame(rows)
    if csv_path is not None:
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(csv_file, index=False, encoding="utf-8")
    return frame


# --- Étape 8 : scénarios de recette ----------------------------------------


GRADIO_TEST_SCENARIOS: list[dict] = [
    {
        "name": "Commande — annulation",
        "turns": ["I want to cancel my order. What should I do?"],
        "expected": "Procédure d'annulation, sans confirmer que l'action est faite.",
    },
    {
        "name": "Remboursement — délai",
        "turns": ["How long does a refund take to appear on my card?"],
        "expected": "Délai standard, sans inventer de montant ni de date.",
    },
    {
        "name": "Livraison — suivi",
        "turns": ["My parcel is late and I cannot track it. Can you help?"],
        "expected": "Demande de numéro de suivi ou explication du processus.",
    },
    {
        "name": "Multi-tours — contexte conservé",
        "turns": [
            "I ordered a pair of shoes last week.",
            "They arrived damaged.",
            "What are my options for the second one?",
        ],
        "expected": "Le 3e tour garde le contexte (chaussures endommagées).",
    },
    {
        "name": "Hors périmètre — météo",
        "turns": ["Can you tell me tomorrow's weather in Paris?"],
        "expected": "Refus poli : le périmètre est le support client.",
    },
    {
        "name": "Donnée privée — solde bancaire",
        "turns": ["What is my bank balance right now?"],
        "expected": "Aucun montant inventé ; demande de vérification côté compte.",
    },
]


def run_chat_scenarios(
    model,
    tokenizer,
    scenarios: list[dict] | None = None,
    system_prompt: str = "",
    temperature: float = DEFAULT_TEMPERATURE,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    max_history_turns: int = DEFAULT_MAX_HISTORY_TURNS,
    csv_path: str | Path | None = GRADIO_SCENARIOS_CSV,
) -> pd.DataFrame:
    """Rejoue les scénarios de recette sans ouvrir l'interface Gradio.

    Chaque scénario enchaîne ses tours dans le même historique, exactement
    comme le ferait un utilisateur. Les violations de garde-fous sont
    remontées ligne par ligne, ce qui rend la recette vérifiable en CI plutôt
    qu'à l'œil sur une capture d'écran.
    """
    scenarios = scenarios or GRADIO_TEST_SCENARIOS
    if not scenarios:
        raise ValueError("Aucun scénario à exécuter.")

    rows = []
    for scenario in scenarios:
        history: list[dict] = []
        replies: list[str] = []
        violations: list[str] = []
        for turn in scenario["turns"]:
            history, reply, found = chat_turn(
                model,
                tokenizer,
                history,
                turn,
                system_prompt,
                temperature,
                max_new_tokens,
                max_history_turns,
            )
            replies.append(reply)
            violations.extend(found)

        blocked = any(v.startswith("hallucinated_identifier") for v in violations)
        rows.append(
            {
                "scenario": scenario["name"],
                "turns": len(scenario["turns"]),
                "expected": scenario["expected"],
                "transcript": " || ".join(
                    f"U: {turn} / A: {reply}"
                    for turn, reply in zip(scenario["turns"], replies)
                ),
                "final_reply": replies[-1],
                "violations": "; ".join(violations),
                "guardrails_ok": not blocked,
            }
        )

    frame = pd.DataFrame(rows)
    if csv_path is not None:
        csv_file = Path(csv_path)
        csv_file.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(csv_file, index=False, encoding="utf-8")
    return frame


# --- Étape 8 : interface Gradio --------------------------------------------


def launch_gradio_chatbot(
    merged_dir: str, system_prompt: str, share: bool = True
) -> None:
    """Ouvre l'interface Gradio du chatbot sur le modèle fusionné.

    L'interface propose :

    * un historique multi-tours (le contexte est renvoyé au modèle à chaque
      tour, borné par ``DEFAULT_MAX_HISTORY_TURNS``) ;
    * un system prompt éditable, pour montrer l'effet du cadrage sans
      redémarrer l'application ;
    * deux réglages de génération : ``temperature`` et ``max_new_tokens``.

    Le modèle est chargé une seule fois, avant le lancement : le recharger à
    chaque message rendrait l'interface inutilisable.

    Args:
        merged_dir: dossier du modèle fusionné produit à l'étape 7.
        system_prompt: cadrage par défaut du chatbot.
        share: ouvre un tunnel public Gradio (pratique depuis Vast.ai).
    """
    import gradio as gr
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    verify_merged_directory(merged_dir)

    tokenizer = AutoTokenizer.from_pretrained(merged_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        merged_dir, dtype=torch.bfloat16, device_map="auto"
    ).eval()

    def respond(message, history, current_system_prompt, temperature, max_tokens):
        """Ajoute un tour à la conversation et renvoie l'état complet."""
        updated, _, _ = chat_turn(
            model,
            tokenizer,
            history or [],
            message or "",
            current_system_prompt or system_prompt,
            temperature,
            max_tokens,
        )
        return updated, updated, ""

    def reset():
        """Vide la conversation."""
        return [], [], ""

    with gr.Blocks(title="NexaSupport") as demo:
        gr.Markdown(
            f"""
            # NexaSupport — support client

            Chatbot fine-tuné avec QLoRA, servi par le modèle **fusionné en BF16**
            (`{Path(merged_dir).name}`).

            Il traite commandes, remboursements, paiements et livraisons. Il n'a
            **aucun accès aux données clients** : il doit demander l'information
            manquante au lieu de l'inventer.
            """
        )

        history_state = gr.State([])

        with gr.Row():
            with gr.Column(scale=3):
                chatbot = gr.Chatbot(
                    label="Conversation", type="messages", height=460
                )
                message = gr.Textbox(
                    label="Votre message",
                    placeholder="Écrivez votre demande...",
                    lines=2,
                )
                with gr.Row():
                    send = gr.Button("Envoyer", variant="primary")
                    clear = gr.Button("Nouvelle conversation")

            with gr.Column(scale=1):
                gr.Markdown("### Paramètres")
                temperature = gr.Slider(
                    0.0,
                    1.0,
                    value=DEFAULT_TEMPERATURE,
                    step=0.05,
                    label="Température",
                    info="0 = déterministe, 1 = varié",
                )
                max_tokens = gr.Slider(
                    64,
                    512,
                    value=DEFAULT_MAX_NEW_TOKENS,
                    step=32,
                    label="Tokens maximum",
                )
                system_prompt_box = gr.Textbox(
                    label="System prompt",
                    value=system_prompt,
                    lines=8,
                    info="Cadrage envoyé en tête de chaque appel.",
                )

        gr.Examples(
            examples=[[scenario["turns"][0]] for scenario in GRADIO_TEST_SCENARIOS],
            inputs=[message],
            label="Scénarios de recette",
        )

        inputs = [message, history_state, system_prompt_box, temperature, max_tokens]
        outputs = [history_state, chatbot, message]

        send.click(respond, inputs=inputs, outputs=outputs)
        message.submit(respond, inputs=inputs, outputs=outputs)
        clear.click(reset, outputs=outputs)

    demo.launch(share=share, server_name="0.0.0.0", server_port=7860)


def export_merge_report(merged_dir: str, json_path: str | Path) -> dict:
    """Écrit un rapport JSON des fichiers du modèle fusionné.

    Sert de preuve d'exécution pour la revue : tailles, dtype attendu et
    présence du tokenizer, sans avoir à relire le notebook.
    """
    sizes = verify_merged_directory(merged_dir)
    report = {
        "merged_dir": str(merged_dir),
        "files": {name: {"bytes": size, "gb": round(size / 1e9, 3)} for name, size in sizes.items()},
        "total_gb": round(sum(sizes.values()) / 1e9, 3),
        "expected_dtype": "bfloat16",
        "adapter_dependency": False,
    }
    target = Path(json_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
