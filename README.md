# Hackaton-QDEF-2026

Repository de travail de notre équipe pour le **Quantum Defense Hackathon 2026**.

L'objectif de ce repository est de centraliser le code, la documentation technique et les différents éléments nécessaires au développement de notre projet pendant le hackathon.

---

## Hackathon

Les principaux sujets proposés pour le hackathon sont disponibles sur la page officielle :

[Quantum Defense Hackathon — Challenges](https://hackathons-artefactadoptai.agorize.com/fr/challenges/hackathon-quantique-defense/pages/challenge?lang=en)

Les quatre grands challenges proposés concernent :

* **French Army** — Use case in support of land operations
* **French Navy** — Use case in support of naval and submarine operations
* **French Air and Space Force** — Use case in support of air and space operations
* **Joint Forces** — Projects covering a need or application common to several branches of the military

Les thématiques proposées couvrent notamment l'optimisation logistique, la cryptographie post-quantique, la détection multi-capteurs, l'optimisation de routes sous contraintes, l'exploitation massive de données, l'extraction de signaux faibles, les simulations scientifiques, la navigation hybride et l'optimisation de systèmes complexes.

> **Important :** les informations officielles et les règles du hackathon sont celles publiées par les organisateurs sur la plateforme du hackathon. Ce repository sert uniquement à organiser notre travail d'équipe.


---

# Règles de collaboration Git

**La règle d'or :**

> `main` doit rester propre et fonctionnel.
> On développe sur une branche, puis on passe par une Pull Request pour intégrer le travail dans `main`.

La branche `main` doit toujours rester dans un état suffisamment stable pour pouvoir être utilisée comme référence par toute l'équipe.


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
**Vous pouvez trouver le workflow plus détaillé [ici](workflow_détaillé.md)**

---

# Pour les nouveaux utilisateurs

Si vous n'avez jamais utilisé Git ou GitHub, pas de panique.

Un guide plus détaillé est disponible ici :

**[Aide pour les nouveaux utilisateurs — Git & GitHub](aide_nouveaux_utilisateurs.md)**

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

