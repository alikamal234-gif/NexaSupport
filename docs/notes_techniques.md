# Notes techniques — choix, limites et risques

Ce document justifie les décisions prises dans le projet. Il sert de support
pour la revue de code et la mise en situation.

---

## 1. Pourquoi le fine-tuning plutôt que le prompt engineering ou le RAG

Les trois approches répondent à des besoins différents.

| Approche | Ce qu'elle apporte | Ce qu'elle ne résout pas |
|---|---|---|
| **Prompt engineering** | Cadre le comportement par consigne | Ne change pas le style appris ; consomme beaucoup de tokens à chaque appel |
| **RAG** | Ajoute de la connaissance externe au moment de la réponse | N'apprend pas un ton ni un format ; nécessite une base documentaire |
| **Fine-tuning** | Modifie le style, le ton et les réflexes du modèle | N'ajoute pas de connaissance fiable ; ne donne pas accès aux données clients |

**Notre besoin** : le modèle de base sait déjà répondre en anglais correctement.
Ce qui lui manque, c'est le **style** du support client de cette boutique —
réponses courtes, ton neutre et procédural, réflexe de demander l'information
manquante au lieu de l'inventer. C'est exactement ce qu'un fine-tuning apprend.

Un RAG aurait été pertinent si le problème avait été « le modèle ne connaît pas
notre politique de remboursement ». Ce n'est pas le cas ici : les politiques
sont décrites dans les réponses du dataset.

---

## 2. Choix du modèle : Llama-3.2-3B-Instruct

- **3 milliards de paramètres** : assez grand pour produire un anglais correct,
  assez petit pour tenir en 4 bits sur 16 Go de VRAM.
- **Version Instruct** : déjà alignée sur le format conversationnel, donc le
  chat template existe et le fine-tuning part d'un modèle qui suit des consignes.
- **Licence** : accès restreint mais accordé aux étudiants, usage pédagogique
  autorisé.

Un modèle de 7B aurait probablement mieux appris, mais n'aurait pas tenu sur une
instance 16 Go en 4 bits avec une séquence de 1 024 tokens et un batch utile.

---

## 3. Décisions sur le dataset

Dataset : `bitext/Bitext-customer-support-llm-chatbot-training-dataset`
(26 872 exemples, 5 colonnes).

| Colonne | Décision | Raison |
|---|---|---|
| `instruction` | → `prompt` | Entrée du modèle |
| `response` | → `completion` | Cible de l'apprentissage |
| `category` | Stratification et analyse, **pas** dans le prompt | En production la catégorie est inconnue : la donner reviendrait à souffler la réponse |
| `intent` | Idem | Même raison, à un niveau plus fin |
| `flags` | **Ignoré** | 394 combinaisons de lettres, pas de sens métier exploitable |

Les placeholders `{{Order Number}}`, `{{Refund Amount}}`, etc. sont **conservés
tels quels**. C'est volontaire : ils apprennent au modèle à demander
l'information manquante plutôt qu'à inventer une valeur plausible.

---

## 4. Split par instruction, pas par ligne

**Le problème.** Le dataset contient 24 635 instructions uniques pour 26 872
lignes : 989 instructions ont plusieurs réponses (jusqu'à 8 variantes). Un
`train_test_split` classique sur les lignes placerait la même question dans le
train **et** dans le test.

**La conséquence.** Le modèle aurait déjà vu la réponse pendant
l'entraînement. Les scores ROUGE-L seraient artificiellement élevés, et la
soutenance porterait sur des chiffres faux.

**La solution.** On découpe la liste des instructions uniques (stratifiée sur
`category`), puis on rattache toutes les lignes d'une instruction au même
ensemble. Vérification dans le notebook : `check_no_leakage()` renvoie 0
instruction commune entre les trois ensembles.

C'est le point technique le plus important du projet côté données, et c'est
aussi celui qui se voit immédiatement dans le notebook.

---

## 5. Quantification 4 bits (NF4)

**Pourquoi.** Un modèle 3B en bf16 pèse 6 Go. Pour l'entraîner en complet, il
faudrait y ajouter les gradients (6 Go) et les états de l'optimiseur Adam
(12 Go) : environ 24 Go, hors budget sur 16 Go de VRAM.

**Comment.** Les poids du modèle de base sont stockés sur 4 bits et **gelés**.
Ils ne sont jamais mis à jour.

- `bnb_4bit_quant_type="nf4"` : NormalFloat4, une quantification adaptée aux
  poids distribués de façon gaussienne. Meilleure que le FP4 naïf sur ce type
  de données.
- `bnb_4bit_compute_dtype=torch.bfloat16` : **le stockage est en 4 bits, mais
  les calculs se font en bf16.** Sans ce réglage, la précision s'effondrerait.
- `bnb_4bit_use_double_quant=True` : les constantes de quantification sont
  elles-mêmes quantifiées, ce qui économise ~0,4 bit par paramètre.

**Coût réel.** On perd un peu de précision sur les poids de base, mais comme ils
sont gelés et que seule l'adaptation LoRA est apprise, l'impact sur la qualité
finale est faible. Le gain mémoire, lui, est décisif.

---

## 6. LoRA : rang, alpha et modules ciblés

Pour une couche linéaire `W` de dimension `d × k`, LoRA apprend deux petites
matrices `A` (`r × k`) et `B` (`d × r`) avec `r ≪ min(d, k)`. La sortie devient :

```
y = Wx + (alpha / r) · B·A·x
```

| Paramètre | Valeur | Justification |
|---|---|---|
| `r` | 16 | Compromis capacité / surapprentissage. Avec 21 k exemples, un rang plus élevé n'apporte rien de mesurable |
| `lora_alpha` | 32 | Facteur d'échelle `alpha / r = 2`. Convention `alpha = 2r` |
| `target_modules` | `q_proj`, `k_proj`, `v_proj`, `o_proj` | Projections de l'attention : c'est là que se jouent le style et la façon de cibler le contexte |
| `lora_dropout` | 0.05 | Régularisation légère, le dataset est de taille moyenne |
| `bias` | `none` | Les biais n'apportent rien de mesurable et alourdissent l'adaptateur |

On ne cible pas les couches MLP (`gate_proj`, `up_proj`, `down_proj`) : cela
triplerait le nombre de paramètres entraînés pour un gain non démontré sur une
tâche de style.

**Ordre de grandeur** : environ 0,3 % des paramètres sont entraînés, soit
~10 M de paramètres pour un adaptateur de ~40 Mo.

---

## 7. `completion_only_loss=True`

Par défaut, la loss se calcule sur **toute** la séquence, y compris le system
prompt et la question. Le modèle apprend alors à reproduire ces parties, ce qui
est inutile et dilue le signal.

Avec `completion_only_loss=True`, les tokens du prompt sont remplacés par
`-100` dans les `labels` (valeur ignorée par la cross-entropy). La loss ne porte
que sur la réponse de l'assistant.

C'est vérifiable dans le notebook : on compte les `-100` et on vérifie qu'ils
couvrent bien toute la partie prompt.

---

## 8. Paramètres d'entraînement

| Paramètre | Valeur | Pourquoi |
|---|---|---|
| `per_device_train_batch_size` | 2 | 16 Go de VRAM avec 1 024 tokens ne permettent pas plus |
| `gradient_accumulation_steps` | 8 | Batch effectif de 16 sans consommer plus de mémoire |
| `learning_rate` | 2e-4 | Valeur usuelle pour LoRA, ~10× plus élevée qu'un fine-tuning complet (moins de paramètres à ajuster) |
| `num_train_epochs` | 2 | Au-delà, le modèle commence à recopier le dataset (loss de validation qui remonte) |
| `max_length` | 1 024 | Couvre la quasi-totalité des séquences mesurées à l'étape 3 |
| `optim` | `paged_adamw_8bit` | Évite les pics mémoire de l'optimiseur |
| `lr_scheduler_type` | `cosine` | Décroissance douce, stable sur 2 époques |
| `warmup_ratio` | 0.03 | Évite un premier pas trop grand sur un modèle quantifié |

Le gradient checkpointing (activé par `prepare_model_for_kbit_training`) échange
de la mémoire contre du temps de calcul : les activations sont recalculées
pendant la passe arrière au lieu d'être stockées.

---

## 9. ROUGE-L : ce que ça mesure, et ce que ça ne mesure pas

**Ce que ça mesure.** La plus longue sous-séquence commune (LCS) entre la
réponse générée et la réponse de référence, convertie en précision, rappel et
F1. Contrairement à BLEU, ROUGE-L ne pénalise pas un changement d'ordre des
mots : sur du texte de support, c'est plus adapté.

**Ce que ça ne mesure pas.**

- Une réponse **correcte mais formulée autrement** obtient un score médiocre.
- Une réponse qui **recopie la référence** sans être utile obtient un bon score.
- Une réponse qui **invente une information** peut être bien notée si elle
  reprend le vocabulaire de la référence.

**D'où l'analyse qualitative.** On regarde les cas extrêmes (meilleures
progressions et régressions) et on teste trois questions pièges à la main :
statut de commande sans numéro, hors sujet, demande ambiguë.

C'est cette combinaison — métrique automatique + lecture humaine — qu'il faut
présenter en soutenance. Un score ROUGE-L seul ne prouve rien.

---

## 10. Fusion de l'adaptateur

**Pourquoi fusionner.** L'adaptateur seul oblige à charger le modèle de base
*puis* l'adaptateur. vLLM doit alors gérer deux artefacts, et certaines
optimisations de batching ne s'appliquent pas. Un modèle fusionné est un modèle
Transformers standard.

**Pourquoi recharger en bf16 et pas en 4 bits.** Les poids de l'adaptateur sont
en bf16 et doivent être additionnés aux poids de base. On ne peut pas les
additionner à des poids quantifiés sur 4 bits — l'opération n'a pas de sens
arithmétique. Il faut donc recharger la base **sans quantification** (~6 Go de
RAM), ce qui est fait sur CPU pour ne pas saturer la VRAM.

`merge_and_unload()` calcule `W + (alpha / r) · B·A`, écrit le résultat dans
`W`, puis supprime les matrices LoRA. Le modèle obtenu ne dépend plus de PEFT.

**Vérification.** On recharge le dossier fusionné sans PEFT et on vérifie que la
génération est équivalente à celle du modèle + adaptateur. Les textes diffèrent
légèrement parce que la génération est échantillonnée (`do_sample=True`), pas
parce que la fusion a échoué.

---

## 11. vLLM et l'environnement séparé

vLLM impose des versions de `torch` et de `transformers` souvent incompatibles
avec celles de l'environnement d'entraînement (BitsAndBytes, TRL, PEFT). Les
installer ensemble casse l'un ou l'autre.

D'où deux environnements virtuels distincts : un pour l'entraînement, un pour
l'inférence. C'est une contrainte d'ingénierie classique en déploiement, pas un
choix esthétique.

Côté configuration vLLM :

- `--dtype bfloat16` : le modèle fusionné est sauvegardé en BF16.
- `--max-model-len 4096` : au-delà, la KV cache ne tient plus sur 16 Go.
- `--gpu-memory-utilization 0.90` : laisse 10 % de VRAM libre pour éviter l'OOM
  pendant le prefilling des longues requêtes.

---

## 12. Limites du projet

1. **Aucun accès aux données clients.** Le modèle ne peut pas consulter un vrai
   statut de commande. Il doit demander l'information — c'est ce qu'on lui
   apprend, mais cela reste une limite fonctionnelle.
2. **ROUGE-L est une métrique de surface.** Voir section 9.
3. **Le dataset est en anglais.** Le chatbot répond en anglais. Un support
   francophone demanderait un autre dataset, ou un dataset traduit avec
   vérification humaine (une traduction automatique dégraderait le style).
4. **Déséquilibre des catégories.** `ACCOUNT` pèse 6× plus que `CANCEL`. Les
   performances sur `CANCEL` seront probablement moins bonnes.
5. **Un seul tour d'évaluation.** Les réponses sont évaluées question par
   question, sans historique. Le comportement en conversation multi-tours n'est
   pas mesuré.
6. **Pas de quantification de l'incertitude.** Le modèle ne sait pas dire « je
   ne suis pas sûr ». Il produit une réponse plausible même quand il ne devrait
   pas.

---

## 13. Risques

| Risque | Impact | Atténuation |
|---|---|---|
| **Hallucination d'informations de compte** | Le client croit à un statut ou un montant inventé | Règles 2 et 3 du system prompt + questions pièges en évaluation |
| **Dérive hors sujet** | Le modèle répond à des questions sans rapport | Règle 1 du system prompt |
| **Sur-apprentissage du dataset** | Le modèle recopie des réponses inadaptées au cas du client | 2 époques maximum, suivi de la loss de validation, dropout LoRA |
| **Fuite de données entre train et test** | Scores d'évaluation faux | Split par instruction + `check_no_leakage()` |
| **Coût GPU imprévu sur Vast.ai** | Instance facturée pendant l'inactivité | Éteindre l'instance après chaque session ; sauvegarder l'adaptateur hors de l'instance |
| **API exposée sans authentification** | N'importe qui peut consommer le GPU | vLLM n'a pas d'auth par défaut : garder l'accès derrière un tunnel SSH, ne pas ouvrir le port publiquement |
| **Fuite du token Hugging Face** | Usurpation du compte | Token uniquement en variable d'environnement, `.env` et `.token` dans le `.gitignore` |

---

## 14. Améliorations possibles

- **Augmenter les exemples de demande d'information** pour renforcer le réflexe
  « je demande le numéro de commande » plutôt que « j'invente un statut ».
- **Pondérer les catégories sous-représentées** (`CANCEL`, `SUBSCRIPTION`) pour
  corriger le déséquilibre.
- **Ajouter un RAG** au-dessus des politiques de l'entreprise : le fine-tuning
  donne le style, le RAG donnerait les faits à jour.
- **Évaluer en multi-tours** avec des conversations complètes, pas seulement
  des questions isolées.
- **Ajouter un filtre de sortie** qui rejette les réponses contenant un numéro
  de commande ou un montant non fourni par l'utilisateur.
