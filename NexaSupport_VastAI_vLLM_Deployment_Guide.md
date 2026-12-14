# NexaSupport — Guide complet de déploiement sur Vast.ai avec vLLM

## 1. Présentation du projet

Ce document décrit toutes les étapes nécessaires pour déployer le modèle **NexaSupport**, fine-tuné avec QLoRA, sur une instance GPU Vast.ai.

L'objectif est de pouvoir supprimer une ancienne instance GPU et en créer une nouvelle sans refaire le fine-tuning.

Le workflow comprend :

1. Créer une instance GPU sur Vast.ai.
2. Générer ou retrouver une clé SSH publique sur Windows.
3. Ajouter cette clé dans Vast.ai.
4. Se connecter à l'instance avec SSH.
5. Préparer l'environnement Python.
6. Créer les dossiers du projet sur Vast.ai.
7. Transférer l'adapter depuis le PC local.
8. Restaurer ou télécharger le modèle de base.
9. Installer et configurer vLLM.
10. Démarrer le serveur avec l'adapter LoRA.
11. Créer un tunnel SSH.
12. Tester l'API avec PowerShell et Postman.

### Technologies utilisées

- **Vast.ai** : hébergement GPU.
- **Windows PowerShell** : commandes locales et connexion SSH.
- **SSH / SCP** : connexion et transfert de fichiers.
- **Python** : environnement d'exécution.
- **Hugging Face / PEFT** : modèle de base et adapter LoRA.
- **vLLM** : serveur d'inférence.
- **Postman** : tests de l'API.

---

## 2. Architecture du déploiement

Le PC local conserve le projet et l'adapter entraîné. Vast.ai héberge le modèle de base et exécute le serveur vLLM.

```text
PC LOCAL — Windows
│
└── NexaSupport/
    ├── adapters/
    │   └── nexasupport/
    │       ├── adapter_config.json
    │       ├── adapter_model.safetensors
    │       └── fichiers associés
    │
    ├── scripts/
    │   └── vllm_deployment_api_testing.py
    │
    └── README.md

             │
             │ SCP / SSH
             ▼

VAST.AI — GPU INSTANCE
│
└── /workspace/customer-support-ai/
    │
    ├── adapters/
    │   └── nexasupport/
    │       ├── adapter_config.json
    │       ├── adapter_model.safetensors
    │       └── fichiers associés
    │
    ├── base-model/
    │   └── fichiers du modèle de base
    │
    ├── reports/
    ├── scripts/
    └── vllm.log
         │
         ▼
      vLLM Server
      Port 8000
         │
         ▼
      SSH Tunnel
         │
         ▼
      Windows / Postman
      http://localhost:8000
```

**Principe important :** l'adapter LoRA n'est pas le modèle complet. Il doit être utilisé avec le modèle de base correspondant à celui qui a servi pendant le fine-tuning.

---

# 3. Création d'une instance GPU sur Vast.ai

## 3.1. Accéder à Vast.ai

Ouvrir :

https://vast.ai/

Puis :

1. Se connecter à son compte.
2. Accéder à la recherche des instances GPU.
3. Choisir une machine compatible avec le modèle et vLLM.
4. Vérifier la mémoire GPU disponible.
5. Vérifier l'espace de stockage.
6. Vérifier que l'accès SSH est disponible.
7. Choisir une image avec un environnement CUDA compatible.
8. Créer l'instance.

## 3.2. Informations à récupérer

Après la création, récupérer les informations de connexion SSH affichées dans Vast.ai :

- Adresse IP publique.
- Port SSH attribué.
- Nom d'utilisateur.
- Éventuellement les informations de clé SSH.

Notre ancienne instance utilisait :

```text
IP       : 115.66.13.186
SSH Port : 10057
User     : root
```

Ces informations sont propres à l'ancienne instance. Une nouvelle instance aura normalement une nouvelle adresse IP et un nouveau port.

---

# 4. Configuration de la clé SSH sur Windows

Cette section est exécutée dans **Windows PowerShell**, sur le PC local.

La clé SSH permet de s'authentifier auprès de Vast.ai sans saisir un mot de passe à chaque connexion.

## 4.1. Vérifier si une clé SSH existe déjà

Ouvrir PowerShell et exécuter :

```powershell
Get-ChildItem "$env:USERPROFILE\.ssh"
```

Le dossier peut contenir des fichiers comme :

```text
.ssh/
├── id_rsa
├── id_rsa.pub
├── id_ed25519
└── id_ed25519.pub
```

Les fichiers terminés par `.pub` sont les clés publiques.

Les fichiers sans `.pub` sont les clés privées.

**Ne jamais partager une clé privée.**

## 4.2. Générer une nouvelle clé SSH

Si aucune clé n'existe, générer une clé Ed25519 :

```powershell
ssh-keygen -t ed25519 -C "vast-ai"
```

PowerShell demande où enregistrer la clé :

```text
Enter file in which to save the key:
```

Appuyer sur `Entrée` pour utiliser le chemin proposé :

```text
C:\Users\YOUR_USER\.ssh\id_ed25519
```

Une demande de passphrase apparaît. Il est possible d'en définir une pour protéger la clé privée.

Deux fichiers sont créés :

```text
C:\Users\YOUR_USER\.ssh\id_ed25519
C:\Users\YOUR_USER\.ssh\id_ed25519.pub
```

- `id_ed25519` : clé privée, conservée uniquement sur le PC.
- `id_ed25519.pub` : clé publique, à ajouter dans Vast.ai.

Si une clé existe déjà et fonctionne, il n'est pas nécessaire d'en générer une nouvelle.

## 4.3. Afficher la clé publique

Exécuter :

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"
```

Le résultat ressemble à :

```text
ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAA... vast-ai
```

Copier toute la ligne.

Pour copier directement la clé dans le presse-papiers :

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | Set-Clipboard
```

## 4.4. Vérifier les fichiers SSH

Vérifier la clé privée :

```powershell
Test-Path "$env:USERPROFILE\.ssh\id_ed25519"
```

Vérifier la clé publique :

```powershell
Test-Path "$env:USERPROFILE\.ssh\id_ed25519.pub"
```

Le résultat attendu pour les deux commandes est :

```text
True
```

## 4.5. Ajouter la clé publique dans Vast.ai

1. Ouvrir https://vast.ai/.
2. Se connecter au compte.
3. Accéder aux paramètres du compte.
4. Rechercher la section des clés SSH.
5. Ajouter une nouvelle clé SSH.
6. Coller le contenu complet de `id_ed25519.pub`.
7. Enregistrer la clé.

La clé publique est maintenant associée au compte Vast.ai.

Lors de la création d'une instance, vérifier que cette clé est bien prise en compte par la configuration SSH de l'instance.

**Attention :** ajouter une clé au compte ne signifie pas automatiquement que toutes les instances existantes l'utilisent. Vérifier la configuration de la nouvelle instance.

---

# 5. Connexion SSH à Vast.ai

## 5.1. Vérifier SSH sur Windows

Dans PowerShell :

```powershell
ssh -V
```

Vérifier également SCP :

```powershell
scp
```

## 5.2. Se connecter avec la clé SSH

Utiliser les informations de la nouvelle instance :

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -p NOUVEAU_PORT root@NOUVELLE_IP
```

Exemple avec notre ancienne instance :

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -p 10057 root@115.66.13.186
```

Lors de la première connexion, accepter l'empreinte de la machine si elle est attendue.

## 5.3. Vérifier la connexion

Une fois connecté :

```bash
whoami
```

```bash
pwd
```

```bash
hostname
```

```bash
nvidia-smi
```

```bash
df -h
```

Ces commandes permettent de vérifier l'utilisateur, le répertoire courant, la machine, le GPU et l'espace disque.

## 5.4. Déboguer une connexion SSH

Pour afficher les détails de l'authentification :

```powershell
ssh -v -i "$env:USERPROFILE\.ssh\id_ed25519" -p NOUVEAU_PORT root@NOUVELLE_IP
```

Si la connexion échoue, vérifier :

- l'adresse IP ;
- le port SSH ;
- l'état de l'instance ;
- la clé publique ajoutée dans Vast.ai ;
- le chemin de la clé privée utilisée.

---

# 6. Préparation de l'environnement sur Vast.ai

Toutes les commandes de cette section sont exécutées dans le terminal SSH de Vast.ai.

## 6.1. Mettre à jour les outils système

```bash
apt-get update
```

Installer les outils nécessaires :

```bash
apt-get install -y python3 python3-pip python3-venv git curl wget unzip
```

Vérifier Python :

```bash
python3 --version
```

Vérifier pip :

```bash
python3 -m pip --version
```

## 6.2. Vérifier le GPU et CUDA

```bash
nvidia-smi
```

Si PyTorch est installé :

```bash
python3 -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

## 6.3. Créer l'environnement virtuel

Nous avons utilisé un environnement nommé `.venv-vllm`.

```bash
python3 -m venv /workspace/.venv-vllm
```

Activer l'environnement :

```bash
source /workspace/.venv-vllm/bin/activate
```

Mettre pip à jour :

```bash
python -m pip install --upgrade pip
```

Vérifier l'environnement :

```bash
which python
```

```bash
python --version
```

## 6.4. Installer vLLM

L'installation de vLLM dépend de la version de Python, de PyTorch, de CUDA et du GPU.

Dans notre précédent déploiement, la version utilisée était :

```text
vLLM 0.33.0
```

Si la nouvelle instance est compatible avec cette version :

```bash
python -m pip install vllm==0.33.0
```

Vérifier l'installation :

```bash
python -m pip show vllm
```

```bash
vllm --version
```

**Attention :** ne pas forcer une installation incompatible. Si l'installation échoue à cause de CUDA, PyTorch ou de l'architecture GPU, utiliser les instructions d'installation vLLM adaptées à l'image de la nouvelle instance.

---

# 7. Création du dossier de projet sur Vast.ai

## 7.1. Créer le dossier principal

```bash
mkdir -p /workspace/customer-support-ai
```

Entrer dans le dossier :

```bash
cd /workspace/customer-support-ai
```

## 7.2. Créer les sous-dossiers

```bash
mkdir -p adapters
mkdir -p base-model
mkdir -p reports
mkdir -p scripts
```

Ou en une seule commande :

```bash
mkdir -p /workspace/customer-support-ai/{adapters,base-model,reports,scripts}
```

## 7.3. Vérifier la structure

```bash
find /workspace/customer-support-ai -maxdepth 3 -type d
```

Structure attendue :

```text
/workspace/customer-support-ai/
│
├── adapters/
├── base-model/
├── reports/
└── scripts/
```

---

# 8. Préparation de l'adapter sur le PC local

Cette section est exécutée sur **Windows PowerShell**.

## 8.1. Localiser l'adapter

Notre adapter local se trouvait dans :

```text
C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters\nexasupport
```

Le dossier contient les poids et la configuration de l'adapter.

## 8.2. Vérifier les fichiers

```powershell
Get-ChildItem "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters\nexasupport"
```

Les fichiers essentiels sont :

```text
nexasupport/
├── adapter_config.json
├── adapter_model.safetensors
└── fichiers associés au tokenizer et à l'entraînement
```

Vérifier la taille totale :

```powershell
Get-ChildItem "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters\nexasupport" -Recurse |
Measure-Object -Property Length -Sum
```

## 8.3. Comprendre les fichiers

- `adapter_config.json` : configuration LoRA et référence au modèle de base.
- `adapter_model.safetensors` : poids entraînés de l'adapter.
- Les autres fichiers peuvent contenir des informations de tokenizer ou de configuration.

Ne pas transférer uniquement le fichier des poids : conserver le dossier complet de l'adapter.

---

# 9. Transfert de l'adapter depuis Windows vers Vast.ai

Nous utilisons SCP pour transférer les fichiers.

## 9.1. Transfert direct avec SCP

Exécuter cette commande dans **Windows PowerShell**, et non dans le terminal SSH :

```powershell
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -P 10057 -r "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters" root@115.66.13.186:/workspace/customer-support-ai/
```

Pour une nouvelle instance, remplacer le port et l'adresse IP.

Explication :

- `scp` : transfert sécurisé de fichiers.
- `-i` : chemin de la clé privée.
- `-P` : port SSH.
- `-r` : transfert récursif.
- Le premier chemin est le dossier local.
- La dernière partie est la destination sur Vast.ai.

La destination attendue est :

```text
/workspace/customer-support-ai/adapters/nexasupport/
```

## 9.2. Vérifier le transfert sur Vast.ai

Se connecter à l'instance :

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -p 10057 root@115.66.13.186
```

Puis vérifier :

```bash
ls -lah /workspace/customer-support-ai/
```

```bash
ls -lah /workspace/customer-support-ai/adapters/
```

```bash
ls -lah /workspace/customer-support-ai/adapters/nexasupport/
```

Vérifier les fichiers essentiels :

```bash
test -f /workspace/customer-support-ai/adapters/nexasupport/adapter_config.json && echo "adapter_config.json OK"
```

```bash
test -f /workspace/customer-support-ai/adapters/nexasupport/adapter_model.safetensors && echo "adapter_model.safetensors OK"
```

## 9.3. Alternative : compresser l'adapter avant le transfert

Si le transfert direct est lent, créer une archive ZIP sur Windows :

```powershell
Compress-Archive `
  -Path "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters\nexasupport" `
  -DestinationPath "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\nexasupport-adapter.zip" `
  -Force
```

Transférer l'archive :

```powershell
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -P 10057 "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\nexasupport-adapter.zip" root@115.66.13.186:/workspace/customer-support-ai/
```

Sur Vast.ai :

```bash
cd /workspace/customer-support-ai
```

```bash
unzip -o nexasupport-adapter.zip -d adapters/
```

Vérifier :

```bash
ls -lah /workspace/customer-support-ai/adapters/nexasupport/
```

Cette méthode est une alternative au transfert direct, pas une étape supplémentaire obligatoire.

---

# 10. Préparation du modèle de base

Notre modèle de base est :

```text
meta-llama/Llama-3.2-3B-Instruct
```

Dans le précédent déploiement, le modèle avait été téléchargé dans :

```text
/workspace/customer-support-ai/base-model
```

## 10.1. Vérifier si le modèle est déjà présent

Sur Vast.ai :

```bash
ls -lah /workspace/customer-support-ai/base-model/
```

Si les fichiers du modèle sont présents, passer à la validation.

Si le dossier est vide, télécharger le modèle.

## 10.2. Configurer l'accès Hugging Face

Le modèle Llama peut nécessiter l'acceptation des conditions d'accès sur Hugging Face et un token autorisé.

Configurer le token :

```bash
export HF_TOKEN="VOTRE_TOKEN_HUGGING_FACE"
```

Ne jamais publier ce token dans GitHub ou dans un README public.

Installer l'outil de téléchargement :

```bash
python -m pip install -U huggingface_hub
```

Télécharger le modèle :

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='meta-llama/Llama-3.2-3B-Instruct', local_dir='/workspace/customer-support-ai/base-model', token=True)"
```

Vérifier :

```bash
ls -lah /workspace/customer-support-ai/base-model/
```

Le dossier doit contenir les fichiers du modèle et sa configuration.

---

# 11. Validation de l'adapter et du modèle

Activer l'environnement :

```bash
source /workspace/.venv-vllm/bin/activate
```

Vérifier que l'adapter existe :

```bash
test -d /workspace/customer-support-ai/adapters/nexasupport && echo "Adapter directory OK"
```

Vérifier la configuration :

```bash
cat /workspace/customer-support-ai/adapters/nexasupport/adapter_config.json
```

Vérifier les poids :

```bash
ls -lh /workspace/customer-support-ai/adapters/nexasupport/adapter_model.safetensors
```

Vérifier le modèle de base :

```bash
ls -lah /workspace/customer-support-ai/base-model/
```

Vérifier vLLM :

```bash
vllm --version
```

Vérifier PyTorch et CUDA :

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA disponible:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Non disponible')"
```

---

# 12. Lancement du serveur vLLM avec LoRA

## 12.1. Configuration utilisée

| Paramètre | Valeur |
|---|---|
| Modèle de base | `meta-llama/Llama-3.2-3B-Instruct` |
| Chemin du modèle | `/workspace/customer-support-ai/base-model` |
| Nom de l'adapter | `nexasupport` |
| Chemin de l'adapter | `/workspace/customer-support-ai/adapters/nexasupport` |
| Port API | `8000` |
| LoRA | Activé |
| Rang maximal LoRA | `16` |
| Longueur maximale | `4096` |
| Type de données | `bfloat16` |
| GPU memory utilization | `0.90` |

## 12.2. Démarrer le serveur

Commande utilisée précédemment :

```bash
vllm serve /workspace/customer-support-ai/base-model \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-lora \
  --lora-modules nexasupport=/workspace/customer-support-ai/adapters/nexasupport \
  --max-lora-rank 16 \
  --max-model-len 4096 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90
```

Le serveur reste au premier plan.

Pour l'arrêter :

```text
CTRL + C
```

## 12.3. Démarrer le serveur en arrière-plan

Autre possibilité :

```bash
nohup vllm serve /workspace/customer-support-ai/base-model \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-lora \
  --lora-modules nexasupport=/workspace/customer-support-ai/adapters/nexasupport \
  --max-lora-rank 16 \
  --max-model-len 4096 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90 \
  > /workspace/customer-support-ai/vllm.log 2>&1 < /dev/null & echo "PID: $!"
```

Consulter les logs :

```bash
tail -f /workspace/customer-support-ai/vllm.log
```

Vérifier le processus :

```bash
ps aux | grep vllm
```

Vérifier le GPU :

```bash
nvidia-smi
```

---

# 13. Vérification de l'API directement sur Vast.ai

Avant de tester depuis Windows, vérifier que le serveur fonctionne sur l'instance.

## 13.1. Vérifier les modèles disponibles

```bash
curl http://127.0.0.1:8000/v1/models
```

Le résultat doit présenter le modèle de base et l'adapter nommé :

```text
nexasupport
```

## 13.2. Tester une génération

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nexasupport",
    "messages": [
      {
        "role": "user",
        "content": "Where is my order?"
      }
    ],
    "temperature": 0.3,
    "max_tokens": 200
  }'
```

Si une réponse est générée, le serveur est opérationnel.

---

# 14. Création du tunnel SSH sur Windows

Le serveur vLLM écoute sur le port `8000` de Vast.ai.

Pour y accéder depuis Windows sans exposer directement l'API sur Internet, créer un tunnel SSH.

Ouvrir une nouvelle fenêtre PowerShell sur le PC local :

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -N -p 10057 -L 8000:localhost:8000 root@115.66.13.186
```

Pour une nouvelle instance, remplacer le port et l'adresse IP.

Explication :

- `-i` : utilise la clé privée.
- `-N` : ne lance pas de commande distante.
- `-p` : port SSH.
- `-L 8000:localhost:8000` : redirige le port local 8000 vers le port 8000 de l'instance.

Garder cette fenêtre PowerShell ouverte pendant les tests.

## 14.1. Vérifier le tunnel

Ouvrir une deuxième fenêtre PowerShell :

```powershell
Invoke-RestMethod http://localhost:8000/v1/models
```

Si les modèles sont affichés, le tunnel fonctionne.

---

# 15. Tester l'API avec Windows PowerShell

## 15.1. Vérifier les modèles

```powershell
Invoke-RestMethod -Uri "http://localhost:8000/v1/models" -Method Get
```

## 15.2. Envoyer une requête Chat Completion

```powershell
$body = @{
    model = "nexasupport"
    messages = @(
        @{
            role = "user"
            content = "I received the wrong product. What can I do?"
        }
    )
    temperature = 0.3
    max_tokens = 200
} | ConvertTo-Json -Depth 10

Invoke-RestMethod `
    -Uri "http://localhost:8000/v1/chat/completions" `
    -Method Post `
    -ContentType "application/json" `
    -Body $body
```

La réponse doit contenir le texte généré par NexaSupport.

---

# 16. Tester avec Postman

## 16.1. Créer une requête

- Méthode : `POST`
- URL : `http://localhost:8000/v1/chat/completions`

## 16.2. Configurer les Headers

```text
Content-Type: application/json
```

## 16.3. Configurer le Body

Sélectionner :

```text
Body → raw → JSON
```

Utiliser ce JSON :

```json
{
  "model": "nexasupport",
  "messages": [
    {
      "role": "user",
      "content": "Where is my order?"
    }
  ],
  "temperature": 0.3,
  "max_tokens": 200
}
```

Cliquer sur **Send**.

## 16.4. Scénarios métier testés

Nous avons déjà testé les cinq scénarios suivants :

| Scénario | Objectif |
|---|---|
| Order status | Demander le statut d'une commande |
| Refund | Demander un remboursement |
| Payment | Signaler un problème de paiement |
| Delivery | Signaler un problème de livraison |
| Claim | Déposer une réclamation |

Le modèle génère des réponses cohérentes et polies, mais il ne peut pas consulter réellement les commandes ni exécuter des remboursements sans intégration avec un backend métier.

---

# 17. Arrêter et redémarrer le serveur

## 17.1. Identifier le processus

```bash
ps aux | grep vllm
```

## 17.2. Arrêter le processus

Remplacer `PID` par le numéro de processus obtenu précédemment :

```bash
kill PID
```

Si nécessaire :

```bash
pkill -f "vllm serve"
```

## 17.3. Relancer le serveur

Activer l'environnement :

```bash
source /workspace/.venv-vllm/bin/activate
```

Relancer la commande de démarrage de la section 12.

Vérifier les logs :

```bash
tail -f /workspace/customer-support-ai/vllm.log
```

---

# 18. Dépannage

## Problème 1 : SSH ne fonctionne pas

Vérifier l'IP, le port, l'état de l'instance et la clé publique.

```powershell
ssh -v -i "$env:USERPROFILE\.ssh\id_ed25519" -p NOUVEAU_PORT root@NOUVELLE_IP
```

## Problème 2 : SCP échoue ou timeout

Vérifier :
- que l'instance est démarrée ;
- que le port SSH est correct ;
- que le chemin local existe ;
- que le chemin distant existe ;
- que le transfert est lancé depuis Windows vers Vast.ai.

Commande :

```powershell
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -P NOUVEAU_PORT -r "CHEMIN_LOCAL" root@NOUVELLE_IP:/workspace/customer-support-ai/
```

## Problème 3 : Adapter introuvable

```bash
find /workspace/customer-support-ai/adapters -maxdepth 3 -type f
```

Vérifier que le chemin est bien :

```text
/workspace/customer-support-ai/adapters/nexasupport
```

## Problème 4 : Modèle de base introuvable

```bash
ls -lah /workspace/customer-support-ai/base-model/
```

Le dossier doit contenir les fichiers du modèle.

## Problème 5 : vLLM ne démarre pas

Consulter les logs :

```bash
tail -n 100 /workspace/customer-support-ai/vllm.log
```

Vérifier le GPU :

```bash
nvidia-smi
```

Vérifier vLLM :

```bash
vllm --version
```

Vérifier CUDA :

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

## Problème 6 : Le port 8000 est déjà utilisé

```bash
ss -ltnp | grep 8000
```

Identifier le processus qui utilise le port avant de le stopper.

## Problème 7 : Le tunnel SSH ne fonctionne pas

Vérifier que le serveur vLLM fonctionne sur Vast.ai, puis recréer le tunnel :

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -N -p NOUVEAU_PORT -L 8000:localhost:8000 root@NOUVELLE_IP
```

## Problème 8 : La clé SSH est refusée

Vérifier que :

- La clé publique complète a été ajoutée dans Vast.ai.
- L'instance utilise cette clé.
- Le fichier privé `id_ed25519` existe sur Windows.
- Le bon chemin de clé est utilisé.
- Les informations SSH correspondent à la nouvelle instance.

---

# 19. Récapitulatif des commandes essentielles

## 19.1. Windows PowerShell

**Vérifier les clés SSH :**

```powershell
Get-ChildItem "$env:USERPROFILE\.ssh"
```

**Générer une clé :**

```powershell
ssh-keygen -t ed25519 -C "vast-ai"
```

**Afficher la clé publique :**

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub"
```

**Copier la clé publique :**

```powershell
Get-Content "$env:USERPROFILE\.ssh\id_ed25519.pub" | Set-Clipboard
```

**Se connecter :**

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -p NOUVEAU_PORT root@NOUVELLE_IP
```

**Transférer l'adapter :**

```powershell
scp -i "$env:USERPROFILE\.ssh\id_ed25519" -P NOUVEAU_PORT -r "C:\Users\Youcode\Documents\Briefs_IA\NexaSupport\adapters" root@NOUVELLE_IP:/workspace/customer-support-ai/
```

**Créer le tunnel SSH :**

```powershell
ssh -i "$env:USERPROFILE\.ssh\id_ed25519" -N -p NOUVEAU_PORT -L 8000:localhost:8000 root@NOUVELLE_IP
```

**Vérifier l'API :**

```powershell
Invoke-RestMethod http://localhost:8000/v1/models
```

## 19.2. Vast.ai

**Créer les dossiers :**

```bash
mkdir -p /workspace/customer-support-ai/{adapters,base-model,reports,scripts}
```

**Créer l'environnement :**

```bash
python3 -m venv /workspace/.venv-vllm
```

**Activer l'environnement :**

```bash
source /workspace/.venv-vllm/bin/activate
```

**Vérifier l'adapter :**

```bash
ls -lah /workspace/customer-support-ai/adapters/nexasupport/
```

**Vérifier le modèle :**

```bash
ls -lah /workspace/customer-support-ai/base-model/
```

**Vérifier le GPU :**

```bash
nvidia-smi
```

**Démarrer vLLM :**

```bash
vllm serve /workspace/customer-support-ai/base-model \
  --host 0.0.0.0 \
  --port 8000 \
  --enable-lora \
  --lora-modules nexasupport=/workspace/customer-support-ai/adapters/nexasupport \
  --max-lora-rank 16 \
  --max-model-len 4096 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.90
```

**Vérifier les modèles :**

```bash
curl http://127.0.0.1:8000/v1/models
```

---

# 20. Recréer le déploiement sur une nouvelle instance

L'objectif est de ne pas refaire le fine-tuning.

L'adapter entraîné reste conservé sur le PC local. Une nouvelle instance Vast.ai sert à restaurer les fichiers et à exécuter le modèle.

| Étape | Action | Environnement |
|---|---|---|
| 1 | Créer une instance GPU | Vast.ai |
| 2 | Vérifier ou générer la clé SSH | Windows |
| 3 | Ajouter la clé publique au compte Vast.ai | Vast.ai |
| 4 | Récupérer IP et port SSH | Vast.ai |
| 5 | Se connecter avec SSH | Windows |
| 6 | Vérifier le GPU | Vast.ai |
| 7 | Créer les dossiers du projet | Vast.ai |
| 8 | Créer l'environnement Python | Vast.ai |
| 9 | Installer une version compatible de vLLM | Vast.ai |
| 10 | Transférer `adapters/nexasupport` | Windows → Vast.ai |
| 11 | Restaurer ou télécharger le modèle de base | Vast.ai |
| 12 | Vérifier l'adapter et le modèle | Vast.ai |
| 13 | Démarrer le serveur vLLM | Vast.ai |
| 14 | Créer le tunnel SSH | Windows |
| 15 | Tester l'API | Windows / Postman |

## 20.1. Éléments à conserver sur le PC local

- Le dossier `adapters/nexasupport`.
- Le code de test API.
- Les scripts de déploiement.
- Le README.
- La clé SSH privée, conservée de manière sécurisée.
- La clé SSH publique.

## 20.2. Éléments à restaurer sur la nouvelle instance

```text
/workspace/customer-support-ai/
├── adapters/
│   └── nexasupport/
├── base-model/
├── reports/
└── scripts/
```

Le modèle de base peut être retéléchargé depuis Hugging Face si nécessaire.

Il n'est pas nécessaire de refaire l'entraînement QLoRA si l'adapter sauvegardé est complet et correspond toujours au même modèle de base.

**Attention avant de supprimer l'ancienne instance :**

1. Vérifier que l'adapter existe sur le PC local.
2. Vérifier la présence de `adapter_config.json`.
3. Vérifier la présence de `adapter_model.safetensors`.
4. Conserver les scripts et fichiers utiles.
5. Vérifier que les fichiers sauvegardés peuvent être relus.

---

# 21. État final du déploiement

À la fin des opérations :

- Le modèle de base est disponible sur Vast.ai.
- L'adapter QLoRA `nexasupport` est chargé par vLLM.
- Le serveur expose une API compatible OpenAI.
- Le modèle est accessible avec le nom `nexasupport`.
- Windows accède à l'API via le tunnel SSH.
- Postman peut envoyer des requêtes et recevoir les réponses.

### Endpoints principaux

**Vérifier les modèles :**

```text
GET http://localhost:8000/v1/models
```

**Générer une réponse :**

```text
POST http://localhost:8000/v1/chat/completions
```

**Résultat attendu :** NexaSupport peut être redéployé sur une nouvelle instance GPU sans refaire le fine-tuning, en restaurant l'adapter sauvegardé et le modèle de base correspondant.