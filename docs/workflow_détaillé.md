# Règles de collaboration Git

## Règle principale : NE PAS travailler directement sur `main`

**Ne développez pas directement sur `main`.**

La branche `main` doit toujours rester dans un état suffisamment stable pour pouvoir être utilisée comme référence par toute l'équipe.

GitHub recommande justement l'utilisation de branches pour isoler les développements et les Pull Requests pour proposer puis relire les modifications avant leur intégration.

Le workflow que nous utiliserons est donc :

```text
                     ┌── feature/ma-fonctionnalite
                     │
                     │       développement
                     │             │
                     │             ▼
main ────────────────┼─────── Pull Request ───────► main
                     │
                     └── fix/mon-bug
```

En pratique :

```text
main
 │
 ├── feature/ajout-api
 │
 ├── feature/interface
 │
 ├── feature/algorithme-quantique
 │
 └── fix/erreur-import
```

Chaque membre travaille sur sa propre branche.

---

# Pourquoi utiliser des branches ?

Si deux personnes travaillent directement sur `main`, elles peuvent facilement :

* écraser accidentellement les modifications de quelqu'un ;
* introduire du code qui ne fonctionne plus ;
* créer des conflits difficiles à résoudre ;
* rendre impossible l'identification de l'origine d'un problème.

Avec les branches, chacun peut travailler indépendamment.

Une branche doit généralement correspondre à **une fonctionnalité, une tâche ou une correction**.

Exemples :

```text
feature/ajout-dashboard
feature/implementation-qaoa
feature/chargement-donnees
fix/erreur-calcul-score
docs/architecture
```

Évitez les noms vagues comme :

```text
test
nouvelle-branche
branche-jean
modif
```

---

# Workflow à suivre pour chaque nouvelle tâche

## 1. Toujours partir de `main` à jour

Avant de commencer une nouvelle tâche :

```bash
git checkout main
git pull origin main
```

Vous êtes maintenant sur la dernière version de `main`.

---

## 2. Créer une nouvelle branche

Créez ensuite une branche dédiée à votre tâche :

```bash
git checkout -b feature/nom-de-la-fonctionnalite
```

Par exemple :

```bash
git checkout -b feature/quantum-optimizer
```

Cette commande crée la branche et vous positionne automatiquement dessus.

Vous pouvez vérifier votre branche actuelle avec :

```bash
git branch
```

La branche courante est indiquée par `*`.

Exemple :

```text
  main
* feature/quantum-optimizer
```

---

# 3. Faire ses modifications

Travaillez normalement sur votre code.

Vous pouvez régulièrement regarder ce qui a été modifié avec :

```bash
git status
```

Pour voir précisément les modifications :

```bash
git diff
```

---

# 4. Faire un commit

Une fois qu'une modification cohérente est terminée :

```bash
git add .
```

Puis :

```bash
git commit -m "feat: ajout de l'optimiseur quantique"
```

### Important

Évitez les commits du type :

```text
modif
test
ça marche
update
final
final2
final_final
```

Préférez des messages qui expliquent clairement ce qui a été fait :

```text
feat: ajout du calcul du score
feat: ajout de la visualisation des résultats
fix: correction du calcul de la distance
docs: ajout de la documentation API
refactor: simplification du traitement des données
```

---

# 5. Envoyer sa branche sur GitHub

La première fois :

```bash
git push -u origin feature/nom-de-la-fonctionnalite
```

Exemple :

```bash
git push -u origin feature/quantum-optimizer
```

Les fois suivantes, un simple :

```bash
git push
```

suffit.

---

# 6. Créer une Pull Request

Une fois votre branche envoyée sur GitHub :

1. Allez sur le repository GitHub.
2. GitHub devrait proposer de créer une **Pull Request** pour votre branche.
3. Cliquez sur **Compare & pull request**.
4. Vérifiez que la branche de destination est bien :

```text
main
```

et que votre branche est bien la branche source.

Par exemple :

```text
base: main
compare: feature/quantum-optimizer
```

Une Pull Request permet aux autres membres de l'équipe de regarder les changements avant qu'ils soient intégrés dans `main`.

---

# 7. Faire relire la Pull Request

Avant de merger :

* vérifiez que le code fonctionne ;
* vérifiez que les tests passent ;
* regardez les fichiers modifiés ;
* demandez une review à au moins un membre de l'équipe lorsque c'est pertinent ;
* corrigez les éventuels commentaires.

Une Pull Request n'est pas simplement un bouton permettant de mettre du code dans `main`.

C'est aussi un endroit pour :

* expliquer ce qui a été fait ;
* discuter des choix techniques ;
* détecter des bugs ;
* améliorer le code collectivement.

---

# 8. Merger dans `main`

Une fois la Pull Request validée :

```text
feature/ma-fonctionnalite
           │
           ▼
      Pull Request
           │
       review OK
           │
           ▼
          main
```

La branche peut ensuite être supprimée si elle n'est plus nécessaire.

---

# Workflow complet — résumé

Pour une nouvelle fonctionnalité :

```bash
# 1. Revenir sur main
git checkout main

# 2. Récupérer la dernière version
git pull origin main

# 3. Créer sa branche
git checkout -b feature/ma-fonctionnalite

# 4. Développer...

# 5. Vérifier les modifications
git status

# 6. Ajouter les fichiers
git add .

# 7. Créer un commit
git commit -m "feat: ajout de ma fonctionnalite"

# 8. Envoyer la branche sur GitHub
git push -u origin feature/ma-fonctionnalite
```

Puis :

```text
GitHub
   │
   ▼
Pull Request
   │
   ▼
Review
   │
   ▼
Merge
   │
   ▼
main
```

---

# Rester synchronisé avec `main`

Pendant que vous travaillez, les autres membres peuvent merger leurs modifications dans `main`.

Il est donc important de ne pas rester plusieurs heures ou plusieurs jours avec une branche complètement éloignée de `main`.

Pour récupérer les dernières modifications :

```bash
git checkout main
git pull origin main
```

Puis retournez sur votre branche :

```bash
git checkout feature/ma-fonctionnalite
```

Vous pouvez ensuite intégrer les dernières modifications de `main` dans votre branche :

```bash
git merge main
```

S'il y a des conflits, Git vous indiquera les fichiers concernés.

> **Conseil pour le hackathon :** faites des branches courtes et des Pull Requests petites. Il est beaucoup plus simple de relire et merger une modification de 200 lignes qu'une énorme branche contenant trois jours de développement.

GitHub recommande également de garder les changements isolés et de merger les Pull Requests dès que possible afin de réduire les difficultés de collaboration.

---

# Que faire en cas de conflit ?

Un conflit arrive lorsque Git ne sait pas automatiquement comment combiner deux modifications.

Par exemple :

```text
main
 │
 ├── Alice modifie fichier.py
 │
 └── Bob modifie les mêmes lignes
```

Lorsque vous faites :

```bash
git merge main
```

Git peut signaler un conflit.

Commencez par :

```bash
git status
```

Git indiquera les fichiers concernés.

Ouvrez ensuite les fichiers et recherchez les marqueurs :

```text
<<<<<<< HEAD

votre version

=======

version provenant de main

>>>>>>> main
```

Choisissez manuellement le contenu à conserver, puis supprimez les marqueurs.

Ensuite :

```bash
git add fichier.py
git commit -m "fix: résolution du conflit avec main"
```

Puis :

```bash
git push
```

La Pull Request sera alors mise à jour.

---

# Les commandes Git essentielles

| Commande              | Utilité                               |
| --------------------- | ------------------------------------- |
| `git status`          | Voir l'état actuel du repository      |
| `git branch`          | Voir les branches locales             |
| `git checkout main`   | Aller sur `main`                      |
| `git checkout -b nom` | Créer une branche et s'y placer       |
| `git pull`            | Récupérer les modifications distantes |
| `git add .`           | Préparer les modifications            |
| `git commit -m "..."` | Créer un commit                       |
| `git push`            | Envoyer les commits sur GitHub        |
| `git diff`            | Voir les modifications                |
| `git log`             | Voir l'historique des commits         |
| `git merge main`      | Intégrer `main` dans sa branche       |

---

# À NE JAMAIS FAIRE

## Ne pas travailler directement sur `main`

```bash
# À éviter
git checkout main
# modifications
git add .
git commit
git push
```

Utilisez une branche.

---

## Ne pas faire de `git push --force` sur `main`

Évitez absolument :

```bash
git push --force
```

sur `main`.

Un force push peut réécrire l'historique et supprimer des modifications présentes sur le repository distant.

---

## Ne pas mettre de secrets dans Git

Ne commitez jamais :

```text
API keys
passwords
tokens
credentials
.env
clés privées
```

Par exemple, si votre projet utilise un fichier `.env`, ajoutez-le au `.gitignore` :

```gitignore
.env
.env.*
```

Vous pouvez fournir à la place un fichier :

```text
.env.example
```

contenant uniquement les noms des variables nécessaires :

```text
API_KEY=
DATABASE_URL=
```

mais **jamais les vraies valeurs**.

---

# Structure recommandée pour les commits

Nous utiliserons de préférence les préfixes suivants :

```text
feat:      nouvelle fonctionnalité
fix:       correction d'un bug
docs:      documentation
refactor:  modification du code sans changement fonctionnel
test:      ajout ou modification de tests
chore:     maintenance / configuration
```

Exemples :

```bash
git commit -m "feat: ajout du solveur QAOA"
git commit -m "fix: correction du calcul du score"
git commit -m "docs: ajout de la documentation"
git commit -m "test: ajout des tests du solveur"
```

---

# Pour les nouveaux utilisateurs

Si vous n'avez jamais utilisé Git ou GitHub, pas de panique.

Un guide plus détaillé est disponible ici :

👉 **[Aide pour les nouveaux utilisateurs — Git & GitHub](aide_nouveaux_utilisateurs.md)**

Ce document explique notamment :

* l'installation de Git ;
* la configuration de Git ;
* la connexion à GitHub ;
* le clonage du repository ;
* la création d'une branche ;
* la modification de fichiers ;
* les commits ;
* les `push` ;
* les `pull` ;
* les Pull Requests ;
* les problèmes courants.

---

# Workflow à retenir

Pour la majorité des tâches, retenez simplement :

```bash
git checkout main
git pull origin main

git checkout -b feature/ma-tache

# Je travaille...

git add .
git commit -m "feat: ma modification"
git push -u origin feature/ma-tache
```

Puis sur GitHub :

```text
Pull Request
      ↓
Review
      ↓
Merge
      ↓
main
```

**La règle d'or :**

> `main` doit rester propre et fonctionnel.
> On développe sur une branche, puis on passe par une Pull Request pour intégrer le travail dans `main`.
