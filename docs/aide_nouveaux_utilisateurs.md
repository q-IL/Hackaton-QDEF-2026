# Aide aux nouveaux utilisateurs — Git & GitHub

Ce document est destiné aux personnes qui n'ont jamais ou presque jamais utilisé **Git** et **GitHub**.

L'objectif est de vous permettre de rejoindre le repository du hackathon, travailler sur votre ordinateur et envoyer proprement vos modifications à l'équipe.

---

# 1. Git et GitHub : quelle différence ?

C'est une distinction importante.

### Git

**Git** est l'outil installé sur votre ordinateur qui permet de gérer les versions du code.

Il permet notamment de :

* créer des commits ;
* créer des branches ;
* revenir à une ancienne version ;
* comparer des modifications ;
* fusionner des branches.

### GitHub

**GitHub** est le service en ligne sur lequel notre repository est hébergé.

On peut y :

* stocker le repository ;
* partager le code avec l'équipe ;
* créer des Pull Requests ;
* faire des reviews ;
* gérer les issues ;
* consulter l'historique.

On peut résumer ainsi :

```text
Votre ordinateur
      │
      │ Git
      ▼
Repository local
      │
      │ git push
      ▼
    GitHub
      │
      │ git pull
      ▼
Repository local
```

---

# 2. Installer Git

## Windows

Téléchargez Git depuis le site officiel :

https://git-scm.com/downloads

Installez Git avec les options par défaut si vous ne savez pas quoi choisir.

Ensuite ouvrez :

* PowerShell ;
* Windows Terminal ;
* ou Git Bash.

---

## macOS

Vous pouvez installer Git avec Homebrew :

```bash
brew install git
```

Vous pouvez également installer les outils de développement Apple, qui fournissent Git.

---

## Linux

Sur Ubuntu / Debian :

```bash
sudo apt update
sudo apt install git
```

---

# 3. Vérifier que Git fonctionne

Dans votre terminal :

```bash
git --version
```

Vous devriez obtenir quelque chose ressemblant à :

```text
git version 2.x.x
```

Si une version apparaît, Git est installé.

---

# 4. Configurer votre identité Git

Git doit savoir sous quel nom vous créez vos commits.

Configurez votre nom :

```bash
git config --global user.name "Prénom Nom"
```

Puis votre adresse email :

```bash
git config --global user.email "votre-email@example.com"
```

Utilisez de préférence l'adresse email associée à votre compte GitHub.

Vous pouvez vérifier votre configuration :

```bash
git config --global --list
```

---

# 5. Créer / utiliser son compte GitHub

Allez sur :

https://github.com/

Connectez-vous avec votre compte GitHub.

Un membre de l'équipe doit ensuite vous ajouter comme collaborateur du repository.

Vous devez avoir accès au repository avant de pouvoir y envoyer directement votre branche.

---

# 6. Installer un éditeur de code

Vous pouvez utiliser l'éditeur que vous préférez.

Pour les débutants, **Visual Studio Code** est une bonne option.

https://code.visualstudio.com/

Vous pouvez également utiliser :

* PyCharm ;
* IntelliJ ;
* Cursor ;
* Vim ;
* Emacs ;
* etc.

Git fonctionne indépendamment de l'éditeur utilisé.

---

# 7. Récupérer le repository sur son ordinateur

Le repository doit être cloné **une seule fois** sur votre ordinateur.

Sur GitHub, ouvrez le repository.

Cliquez sur :

```text
Code
```

Puis copiez l'adresse HTTPS du repository.

Elle ressemble à :

```text
https://github.com/ORGANISATION/Hackaton-QDEF-2026.git
```

Dans votre terminal, placez-vous dans le dossier où vous souhaitez stocker le projet.

Par exemple :

```bash
cd Documents
```

Puis clonez le repository :

```bash
git clone https://github.com/ORGANISATION/Hackaton-QDEF-2026.git
```

Git va créer un dossier :

```text
Hackaton-QDEF-2026/
```

Le clonage récupère le repository et son historique, puis configure automatiquement le remote `origin` vers GitHub.

Entrez dans le dossier :

```bash
cd Hackaton-QDEF-2026
```

---

# 8. Vérifier que vous êtes bien dans le repository

Tapez :

```bash
git status
```

Vous devriez obtenir quelque chose ressemblant à :

```text
On branch main
Your branch is up to date with 'origin/main'.

nothing to commit, working tree clean
```

Cela signifie que tout va bien.

---

# 9. Comprendre `origin`

Lorsque vous clonez le repository, Git crée généralement un remote appelé :

```text
origin
```

`origin` correspond au repository GitHub.

Vous pouvez le vérifier avec :

```bash
git remote -v
```

Vous devriez voir quelque chose comme :

```text
origin  https://github.com/ORGANISATION/Hackaton-QDEF-2026.git (fetch)
origin  https://github.com/ORGANISATION/Hackaton-QDEF-2026.git (push)
```

---

# 10. Ne pas travailler directement sur `main`

C'est la règle la plus importante du repository.

**Ne faites pas vos développements directement sur `main`.**

Avant de commencer une tâche :

```bash
git checkout main
git pull origin main
```

Puis créez votre branche :

```bash
git checkout -b feature/ma-tache
```

Par exemple :

```bash
git checkout -b feature/chargement-donnees
```

Vous pouvez vérifier votre branche :

```bash
git branch
```

Vous verrez :

```text
* feature/chargement-donnees
  main
```

L'étoile `*` indique la branche actuelle.

---

# 11. Travailler normalement

Vous pouvez maintenant modifier vos fichiers avec votre éditeur de code.

Par exemple :

```text
Hackaton-QDEF-2026/
├── README.md
├── src/
│   └── main.py
└── tests/
```

Vous modifiez :

```text
src/main.py
```

---

# 12. Vérifier ce que Git a détecté

Après vos modifications :

```bash
git status
```

Git peut afficher :

```text
modified: src/main.py
```

Vous pouvez voir exactement les modifications :

```bash
git diff
```

Prenez l'habitude de faire :

```bash
git status
```

régulièrement.

C'est l'une des commandes les plus utiles lorsque l'on débute.

---

# 13. Créer son premier commit

Lorsque votre modification est prête :

```bash
git add .
```

Cela indique à Git que vous souhaitez inclure les modifications dans le prochain commit.

Vous pouvez vérifier :

```bash
git status
```

Puis créer le commit :

```bash
git commit -m "feat: ajout du chargement des données"
```
```bash
git commit -m "feat: ajout du chargement des données" -m "Récupération asynchrone depuis l'API avec gestion des erreurs."
```
Un commit est simplement un point enregistré dans l'historique du projet.

---

# 14. Envoyer son travail sur GitHub

Votre commit existe pour le moment uniquement sur votre ordinateur.

Pour l'envoyer sur GitHub :

```bash
git push -u origin feature/chargement-donnees
```

La première fois, Git associe votre branche locale à la branche distante.

Les fois suivantes :

```bash
git push
```

suffira.

---

# 15. Créer une Pull Request

Une fois le `push` terminé, allez sur GitHub.

Vous devriez voir une proposition du type :

```text
Compare & pull request
```

Cliquez dessus.

Votre Pull Request doit ressembler à :

```text
base: main
    ←
compare: feature/chargement-donnees
```

Cela signifie :

> "Je souhaite proposer les modifications de ma branche `feature/chargement-donnees` pour les intégrer dans `main`."

Une Pull Request permet aux autres membres de regarder et discuter les changements avant leur intégration.

---

# 16. Que mettre dans une Pull Request ?

Expliquez simplement :

### What ?

Qu'est-ce qui a été développé ?

### Why ?

Pourquoi cette modification est-elle nécessaire ?

### Tests

Comment avez-vous vérifié que cela fonctionne ?

Exemple :

```text
## What

Ajout du chargement des données depuis le fichier CSV.

## Why

Nous avons besoin de charger automatiquement le dataset
pour alimenter l'algorithme.

## Tests

- Testé avec le dataset exemple
- Vérifié les valeurs manquantes
- Les tests unitaires passent
```

---

# 17. Après le merge

Lorsque votre Pull Request est fusionnée dans `main`, votre travail est intégré au projet.

Vous devez ensuite remettre votre copie locale à jour :

```bash
git checkout main
git pull origin main
```

Vous pouvez ensuite supprimer votre ancienne branche locale :

```bash
git branch -d feature/chargement-donnees
```

---

# 18. Commencer une nouvelle tâche

Pour chaque nouvelle tâche, recommencez :

```bash
git checkout main
git pull origin main

git checkout -b feature/nouvelle-tache
```

Puis :

```text
Développement
     ↓
git status
     ↓
git add .
     ↓
git commit
     ↓
git push
     ↓
Pull Request
     ↓
Review
     ↓
Merge
```

---

# 19. Les commandes à connaître absolument

## Voir l'état du repository

```bash
git status
```

À utiliser très souvent.

---

## Voir les branches

```bash
git branch
```

---

## Changer de branche

```bash
git checkout main
```

ou :

```bash
git checkout feature/ma-tache
```

---

## Créer une branche

```bash
git checkout -b feature/ma-tache
```

---

## Récupérer les changements de GitHub

```bash
git pull
```

---

## Préparer les fichiers pour un commit

```bash
git add .
```

---

## Créer un commit

```bash
git commit -m "feat: description de la modification"
```

---

## Envoyer les commits sur GitHub

```bash
git push
```

---

## Voir les modifications

```bash
git diff
```

---

## Voir l'historique

```bash
git log
```

Pour un affichage plus compact :

```bash
git log --oneline
```

---

# 20. Le workflow complet à mémoriser

Pour la plupart des tâches, vous n'aurez besoin que de ceci :

```bash
# Se placer sur main
git checkout main

# Récupérer les dernières modifications
git pull origin main

# Créer sa branche
git checkout -b feature/ma-tache

# ==========================
# Faire son développement
# ==========================

# Vérifier les modifications
git status

# Ajouter les modifications
git add .

# Créer un commit
git commit -m "feat: description"

# Envoyer la branche
git push -u origin feature/ma-tache
```

Puis :

```text
GitHub
   ↓
Pull Request
   ↓
Review
   ↓
Merge
   ↓
main
```

---

# 21. Si quelqu'un a modifié `main` pendant que vous travailliez

C'est normal pendant un travail d'équipe.

Supposons que vous soyez sur :

```text
feature/ma-tache
```

et que quelqu'un ait ajouté du code sur `main`.

Commencez par récupérer `main` :

```bash
git checkout main
git pull origin main
```

Puis retournez sur votre branche :

```bash
git checkout feature/ma-tache
```

Intégrez les dernières modifications :

```bash
git merge main
```

S'il n'y a pas de conflit, tout va bien.

Vous pouvez continuer à travailler.

---

# 22. Si Git signale un conflit

Ne paniquez pas.

Un conflit signifie simplement que deux personnes ont modifié une même partie d'un fichier et que Git ne sait pas automatiquement quelle version conserver.

Commencez par :

```bash
git status
```

Git vous indiquera les fichiers en conflit.

Dans le fichier concerné, vous pourrez voir :

```text
<<<<<<< HEAD
Votre version
=======
Version de main
>>>>>>> main
```

Vous devez décider quelle version conserver, ou combiner les deux.

Supprimez ensuite les marqueurs :

```text
<<<<<<<
=======
>>>>>>>
```

Puis :

```bash
git add fichier_concerne.py
```

et :

```bash
git commit -m "fix: résolution du conflit"
```

Enfin :

```bash
git push
```

---

# 23. Les erreurs classiques des débutants

## Erreur 1 — travailler sur `main`

Évitez :

```bash
git checkout main
# modifications
git add .
git commit
git push
```

Préférez :

```bash
git checkout main
git pull origin main
git checkout -b feature/ma-tache
```

---

## Erreur 2 — oublier de faire `pull`

Avant de commencer une nouvelle tâche :

```bash
git checkout main
git pull origin main
```

Cela vous évite de partir d'une vieille version du projet.

---

## Erreur 3 — faire un énorme commit

Évitez :

```text
feat: tout le projet
```

Préférez plusieurs commits cohérents :

```text
feat: ajout du chargement des données
feat: ajout du preprocessing
test: ajout des tests du preprocessing
```

---

## Erreur 4 — mettre des secrets dans Git

**Ne mettez jamais dans GitHub :**

```text
API_KEY
PASSWORD
TOKEN
PRIVATE_KEY
.env
credentials
```

Utilisez un `.gitignore`.

Exemple :

```gitignore
.env
.env.*
__pycache__/
*.pyc
node_modules/
```

Vous pouvez fournir un fichier `.env.example` :

```text
API_KEY=
```

mais sans vraie clé.

---

## Erreur 5 — utiliser `git push --force` sans savoir pourquoi

Évitez :

```bash
git push --force
```

surtout sur `main`.

Cette commande peut réécrire l'historique distant et supprimer des modifications.

---

# 24. En cas de doute

Les trois commandes à utiliser en premier sont :

```bash
git status
```

```bash
git branch
```

```bash
git log --oneline
```

Elles permettent généralement de comprendre où vous êtes et ce que Git voit.

Si vous ne comprenez pas une erreur Git, **ne faites pas au hasard plusieurs commandes destructrices**.

Copiez le message d'erreur et demandez de l'aide à un membre de l'équipe.

---

# 25. La règle d'or

Retenez simplement ceci :

```text
                 main
                  │
                  │ git pull
                  ▼
           créer une branche
                  │
                  ▼
              travailler
                  │
                  ▼
               commit
                  │
                  ▼
                push
                  │
                  ▼
          Pull Request
                  │
                  ▼
               review
                  │
                  ▼
                merge
                  │
                  ▼
                 main
```

**On ne travaille pas directement sur `main`.**

Chaque nouvelle fonctionnalité ou correction doit avoir sa propre branche et passer par une Pull Request avant d'être intégrée à `main`.
