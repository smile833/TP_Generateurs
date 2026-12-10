# TP : Générateurs, itération et apprentissage Out-of-Core

Détection de fraude sur un flux de transactions, sans charger tout le fichier en mémoire pendant l'entraînement.

**Auteur :** SALIF DIAKITE

## Contenu

| Fichier | Rôle |
|---|---|
| `tp_generateurs.py` | Parties 0 à 4 : génération des données, lecture en flux, batching, entraînement, filtrage |
| `rapport.md` | Partie 5 : mémoire, convergence, scaling |
| `requirements.txt` | Dépendances Python |

## Installation et exécution

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tp_generateurs.py
```

Au premier lancement, le script génère `massive_transactions.csv` (500 000 lignes, environ 196 Mo). Ce fichier n'est pas versionné.

La génération des données charge tout en mémoire (code fourni par l'énoncé). L'entraînement et l'évaluation lisent ensuite le fichier par batches.

## Résultats sur la classe fraude

| Précision | Rappel | F1 |
|---|---|---|
| 0,795 | 0,274 | 0,408 |

Testé avec Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1.
