# Puissance 4 (9×9) avec IA : Minimax, Machine Learning et base de données

Jeu de Puissance 4 sur une grille 9×9, jouable dans le navigateur ou en application de bureau. L'intelligence artificielle combine un algorithme de recherche (Minimax avec élagage alpha-bêta) et un modèle de machine learning entraîné sur des parties stockées dans une base PostgreSQL.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP-F7931E?logo=scikitlearn&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-base%20de%20données-4169E1?logo=postgresql&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-interface-F7DF1E?logo=javascript&logoColor=black)

| Partie en cours : l'IA évalue chaque colonne | Fin de partie IA contre IA : alignement détecté |
|:---:|:---:|
| ![Partie en cours](docs/partie_en_cours.png) | ![IA contre IA](docs/ia_contre_ia.png) |

## Objectif

- Construire une IA capable de jouer et d'expliquer ses choix (score de chaque colonne, coup conseillé).
- Comparer une approche par recherche (Minimax) et une approche par apprentissage (machine learning).
- Collecter les parties dans une base de données pour entraîner et améliorer le modèle.
- Proposer deux interfaces (web et bureau) qui partagent le même moteur d'IA.

## Fonctionnalités

- **4 niveaux d'IA** : aléatoire, Minimax, modèle entraîné et hybride (modèle + Minimax).
- **Aide au jeu** : score de chaque colonne, meilleur coup conseillé et prédiction du gagnant (« Jaune gagne dans N coups »).
- **Modes de jeu** : humain contre IA, IA contre IA, humain contre humain et multijoueur en ligne (créer ou rejoindre une partie avec un code).
- **Historique et relecture** coup par coup, sauvegarde et chargement (fichier JSON ou base de données).
- **Mode peinture** : placer des pions librement pour analyser une position.
- **Deux interfaces** : web (FastAPI + JavaScript) et bureau (Tkinter).

## Intelligence Artificielle

**Recherche Minimax** (`ia_engine.py`)
- Élagage alpha-bêta et approfondissement itératif avec contrôle du temps (~1,8 s par coup).
- Table de transposition pour ne pas recalculer les positions déjà vues.
- Ordonnancement des coups (*killer moves*, *history heuristic*) pour couper plus tôt.
- Prédiction de l'issue : gagnant probable et nombre de coups estimé.

**Modèle de machine learning** (`desktop/train_policy.py`)
- Données : parties enregistrées dans PostgreSQL (parties jouées, parties IA contre IA générées par `bot_selfplay.py`, parties importées).
- Représentation : chaque position est encodée en 3 canaux (pions du joueur, pions de l'adversaire, cases vides).
- Augmentation de données par symétrie miroir.
- Modèle : `MLPClassifier` (scikit-learn), couches 512 → 256 → 128, normalisation `StandardScaler`.
- Évaluation : découpage 80/20 stratifié, accuracy, top-k accuracy et rapport de classification.
- Le modèle prédit la meilleure colonne ; le mode hybride combine ses prédictions avec Minimax.

## Architecture

**Backend**
- API **FastAPI** (Uvicorn) : coups de l'IA, prédiction, sauvegarde des parties.
- Moteur d'IA partagé `ia_engine.py`.
- Base **PostgreSQL** (psycopg2) ; sans base, les parties restent dans le navigateur (IndexedDB).

**Frontend**
- Interface web en **HTML / CSS / JavaScript**.
- Application de bureau en **Tkinter**.

**Base de données** (schéma : [`base_de_donnees/database_schema.sql`](base_de_donnees/database_schema.sql))

| Table | Rôle |
|---|---|
| `users` | Joueurs |
| `games` | Parties : taille de grille, mode d'IA, profondeur, gagnant, coups (JSONB) |
| `moves` | Détail de chaque coup |
| `positions`, `game_positions` | Positions rencontrées et lien avec les parties |
| `symmetries` | Positions symétriques (miroir) |
| `position_stats` | Statistiques par position |

Les doublons sont évités par un hachage des coups (`moves_hash` unique, extension `pgcrypto`).

## Structure du projet

```
puissance-4-game-8-9/
├── ia_engine.py                # Moteur d'IA partagé (Minimax, modèle, hybride, prédiction)
├── connect4_policy_9x9*.pkl    # Modèle entraîné + normaliseur (Git LFS)
├── web/                        # Version web
│   ├── app.py                  # API FastAPI
│   ├── public/                 # index.html, style.css, game.js
│   ├── requirements.txt
│   └── render.yaml             # Déploiement sur Render (web + PostgreSQL)
├── desktop/                    # Version bureau et outils data
│   ├── main.py, game.py        # Application Tkinter
│   ├── train_policy.py         # Entraînement du modèle
│   ├── bot_selfplay.py         # Génération de parties IA contre IA
│   ├── fill_db_random.py       # Remplissage de la base pour les tests
│   ├── database_viewer.py      # Visualisation des parties enregistrées
│   └── bga_*.py                # Import de parties externes
├── base_de_donnees/
│   └── database_schema.sql     # Schéma PostgreSQL
└── docs/                       # Captures d'écran
```

## Installation

1. Installer [Git LFS](https://git-lfs.com/) (nécessaire pour les fichiers `.pkl` du modèle), puis cloner le dépôt :
   ```bash
   git clone https://github.com/bnrabahsalah/puissance-4-game-8-9.git
   cd puissance-4-game-8-9
   ```
2. Lancer la version web :
   ```bash
   cd web
   pip install -r requirements.txt
   uvicorn app:app --port 8000
   ```
3. (Optionnel) Activer PostgreSQL : définir `DATABASE_URL` (voir `render.yaml`) et créer les tables avec `base_de_donnees/database_schema.sql`.
4. (Optionnel) Entraîner le modèle :
   ```bash
   cd desktop
   python bot_selfplay.py     # génère des parties IA contre IA dans la base
   python train_policy.py     # entraîne le MLP et sauvegarde le modèle .pkl
   ```
   Les identifiants de la base se règlent dans un fichier `.env` (`DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_PORT`).

## Accès

- Application web : http://localhost:8000
- Documentation de l'API : http://localhost:8000/docs

## Valeur du projet

L'IA ne se contente pas de jouer : elle explique ses choix (score par colonne, prédiction du gagnant) et s'améliore grâce aux données collectées. Le projet couvre toute la chaîne : collecte en base de données, préparation des données, entraînement et évaluation d'un modèle, puis intégration dans une application web.

## Améliorations futures

- Entraîner un réseau convolutif (CNN) mieux adapté à la grille.
- Ajouter un apprentissage par renforcement (self-play).
- Afficher des statistiques de parties dans un tableau de bord.
- Ajouter des comptes joueurs et un classement en ligne.

## Auteurs

Projet réalisé en binôme par **Rayane Aitbraham** et **Salah Benrabah**, Université d'Évry Paris-Saclay.
Contact : [GitHub](https://github.com/bnrabahsalah) · [LinkedIn](https://www.linkedin.com/in/salah-benrabah-450895301) · benrabahsalah60@gmail.com
