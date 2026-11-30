# Puissance 4 (9×9) avec IA : Minimax, Machine Learning et base de données 🔴🟡

Jeu de Puissance 4 sur une grille **9×9**, jouable dans le navigateur ou en application de bureau, avec une **intelligence artificielle** qui combine un algorithme de recherche (**Minimax alpha-bêta**) et un **modèle de machine learning** entraîné sur des parties stockées dans une base **PostgreSQL**.

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-MLP-F7931E?logo=scikitlearn&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-base%20de%20données-4169E1?logo=postgresql&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-interface-F7DF1E?logo=javascript&logoColor=black)

| Partie en cours : l'IA évalue chaque colonne | Fin de partie IA contre IA : alignement détecté |
|:---:|:---:|
| ![Partie en cours](docs/partie_en_cours.png) | ![IA contre IA](docs/ia_contre_ia.png) |

## ✨ Fonctionnalités

- **4 niveaux d'IA** : aléatoire, **Minimax**, **modèle entraîné** (machine learning) et **hybride** (modèle + Minimax).
- **Aide au jeu** : score de chaque colonne, meilleur coup conseillé et prédiction du gagnant (« Jaune gagne dans N coups »).
- **Modes de jeu** : humain contre IA, IA contre IA, humain contre humain, et **multijoueur en ligne** (créer ou rejoindre une partie avec un code).
- **Historique et relecture** : navigation coup par coup, sauvegarde et chargement (fichier JSON ou base de données).
- **Mode peinture** : placer des pions librement pour analyser une position.
- **Deux interfaces** : web (FastAPI + JavaScript) et bureau (Tkinter), qui partagent le même moteur d'IA (`ia_engine.py`).

## 🧠 Intelligence artificielle

### Recherche Minimax (`ia_engine.py`)
- Minimax avec **élagage alpha-bêta**.
- **Approfondissement itératif** avec **contrôle du temps** (environ 1,8 s par coup par défaut).
- **Table de transposition** pour ne pas recalculer les positions déjà vues.
- **Ordonnancement des coups** : *killer moves* et *history heuristic*, pour couper plus tôt.
- **Prédiction de l'issue** : gagnant probable et nombre de coups estimé.

### Modèle de machine learning (`desktop/train_policy.py`)
- **Données** : parties enregistrées dans PostgreSQL (parties jouées, parties IA contre IA générées par `bot_selfplay.py`, parties importées).
- **Représentation** : chaque position est encodée en 3 canaux (pions du joueur courant, pions de l'adversaire, cases vides).
- **Augmentation de données** : symétrie miroir de chaque position, ce qui double le jeu de données.
- **Modèle** : réseau de neurones `MLPClassifier` (scikit-learn), couches cachées 512 → 256 → 128, avec normalisation `StandardScaler`.
- **Évaluation** : découpage entraînement/test 80/20 stratifié, accuracy, top-k accuracy et rapport de classification.
- Le modèle prédit la meilleure colonne à jouer. Le mode **hybride** combine ses prédictions avec la recherche Minimax.

## 🗄️ Base de données (PostgreSQL)

Schéma complet dans [`base_de_donnees/database_schema.sql`](base_de_donnees/database_schema.sql) :

| Table | Rôle |
|---|---|
| `users` | Joueurs |
| `games` | Parties : taille de grille, mode d'IA, profondeur, gagnant, coups (JSONB) |
| `moves` | Détail de chaque coup |
| `positions`, `game_positions` | Positions rencontrées et lien avec les parties |
| `symmetries` | Positions symétriques (miroir) |
| `position_stats` | Statistiques par position |

Les doublons sont évités grâce à un hachage des coups (`moves_hash` unique, extension `pgcrypto`).

## 🗂️ Structure du projet

```
puissance-4-game-8-9/
├── ia_engine.py                # Moteur d'IA partagé (Minimax, modèle, hybride, prédiction)
├── connect4_policy_9x9*.pkl    # Modèle entraîné + normaliseur (Git LFS)
├── web/                        # Version web
│   ├── app.py                  # API FastAPI (coups de l'IA, prédiction, sauvegarde des parties)
│   ├── public/                 # Interface : index.html, style.css, game.js
│   ├── requirements.txt
│   └── render.yaml             # Déploiement sur Render (web + PostgreSQL)
├── desktop/                    # Version bureau et outils data
│   ├── main.py, game.py        # Application Tkinter
│   ├── train_policy.py         # Entraînement du modèle de machine learning
│   ├── bot_selfplay.py         # Génération de parties IA contre IA
│   ├── fill_db_random.py       # Remplissage de la base pour les tests
│   ├── database_viewer.py      # Visualisation des parties enregistrées
│   └── bga_*.py                # Import de parties externes
├── base_de_donnees/
│   └── database_schema.sql     # Schéma PostgreSQL
└── docs/                       # Captures d'écran
```

## 🚀 Lancer le projet

### Version web (en local)

```bash
git clone https://github.com/bnrabahsalah/puissance-4-game-8-9.git
cd puissance-4-game-8-9/web
pip install -r requirements.txt
uvicorn app:app --port 8000
```

Ouvrir ensuite http://localhost:8000. Sans variable `DATABASE_URL`, l'application fonctionne sans base de données : les parties sont gardées dans le navigateur (IndexedDB).

Pour activer PostgreSQL, définir `DATABASE_URL` (voir `render.yaml`) et créer les tables avec `base_de_donnees/database_schema.sql`.

> Les fichiers `.pkl` du modèle sont stockés avec **Git LFS** : installer [Git LFS](https://git-lfs.com/) avant de cloner pour utiliser les modes « Trained » et « Hybrid ».

### Entraîner le modèle

```bash
cd desktop
python bot_selfplay.py     # génère des parties IA contre IA dans la base
python train_policy.py     # entraîne le MLP et sauvegarde le modèle .pkl
```

Les identifiants de la base se règlent dans un fichier `.env` (`DB_HOST`, `DB_NAME`, `DB_USER`, `DB_PASSWORD`, `DB_PORT`).

## 🛠️ Technologies

**Python** · **FastAPI** · **Uvicorn** · **scikit-learn** (MLPClassifier) · **NumPy** · **PostgreSQL** (psycopg2) · **JavaScript** · **HTML/CSS** · **Tkinter** · **Render** (déploiement)

## 👥 Auteurs

Projet réalisé en binôme par **Rayane Aitbraham** et **Salah Benrabah**, Université d'Évry Paris-Saclay.

Contact : [GitHub](https://github.com/bnrabahsalah) · benrabahsalah60@gmail.com
