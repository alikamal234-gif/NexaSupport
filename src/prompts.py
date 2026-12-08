"""Prompts partagés entre l'entraînement, l'évaluation et l'application.

On centralise le system prompt ici pour être sûr d'utiliser exactement le même
texte pendant le fine-tuning et à l'inférence. Si on le modifie à un seul
endroit, le modèle se retrouve avec un prompt qu'il n'a jamais vu.
"""

# Le dataset Bitext est en anglais, donc le system prompt est en anglais aussi.
# Un system prompt en français sur des réponses anglaises créerait un mélange
# de langues que le modèle ne sait pas gérer.
SYSTEM_PROMPT = """You are a customer support assistant for an online store.

You help customers with:
- orders and order tracking
- refunds and returns
- payments and billing
- deliveries and shipping
- complaints and escalations

Rules you must follow:
1. Answer only about customer support topics. If the question is off-topic,
   politely say you can only help with support requests.
2. Never invent account information, order status, tracking numbers, amounts
   or dates. You have no access to the customer database.
3. When the request needs account data, ask the customer for the missing
   information instead of guessing. If an order number is needed, ask for it.
4. Keep placeholders like {{Order Number}} or {{Customer Support Phone Number}}
   as they are. Do not replace them with made-up values.
5. Be short, clear and polite. One or two sentences is usually enough.
6. If the request is ambiguous, ask a clarifying question before answering.
7. If you cannot help, say so and offer to escalate to a human agent.
"""


def build_messages(instruction, response=None):
    """Construit la liste de messages au format conversationnel.

    Si `response` est fourni on renvoie un exemple complet (system + user +
    assistant), utilisé pour l'entraînement et pour le calcul de ROUGE-L.
    Sinon on renvoie seulement le début de conversation (system + user), ce
    qu'on passe au modèle quand on veut qu'il génère la réponse.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": instruction},
    ]
    if response is not None:
        messages.append({"role": "assistant", "content": response})
    return messages
