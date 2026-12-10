# Rapport du TP : générateurs et apprentissage Out-of-Core

## Protocole
- Fichier : 500 000 lignes, environ 196 Mo (plus que les 50-100 Mo annoncés dans l'énoncé).
- Découpage à la volée : une ligne sur 5 pour le test (100 000), le reste pour l'entraînement (400 000).
- Filtre `feat_0 != 0` : ce jeu synthétique ne contient aucun zéro exact dans `feat_0`, donc aucune ligne n'est écartée ici. Le filtre a été vérifié sur un petit exemple contenant un zéro.

## 1. Mémoire : pourquoi `yield` est critique

Une liste construit et conserve tous ses éléments : sa mémoire croît en O(n). Un générateur produit un élément à la demande et reprend là où il s'était arrêté. La mémoire du pipeline dépend de la taille du batch, pas de celle du fichier (O(batch_size)).

| Approche | Mesure sur 500 000 lignes | Extrapolation à 50 Go de CSV |
|---|---|---|
| Liste de tuples `(x, y)` | environ 337 octets/ligne, soit 168 Mo | environ 43 Go |
| DataFrame (`pd.read_csv`) | 84 Mo | environ 21 Go |
| Générateurs, batch de 1024 | pic d'environ 1 Mo | reste du même ordre |

Avec 8 Go de RAM, les deux premières approches échouent. Les mesures viennent de `tracemalloc` ; l'extrapolation est proportionnelle.

Le filtre est lui aussi paresseux. Chaque ligne doit être lue et analysée pour être testée, mais une ligne invalide est libérée aussitôt et n'entre jamais dans un batch.

À retenir : un **itérable** sait fournir un itérateur (`iter(obj)`), un **itérateur** fournit les éléments un par un (`next`), un **générateur** est un itérateur écrit avec `yield` ou une expression génératrice. Il s'épuise après un parcours, d'où la recréation du flux à chaque epoch.

## 2. Performance : convergence du SGDClassifier

| Entraînement | Précision | Rappel | F1 (fraude) |
|---|---|---|---|
| `fit` sur données complètes | 0,826 | 0,267 | 0,404 |
| Flux, batch 1, 1 epoch | 0,761 | 0,247 | 0,373 |
| Flux, batch 32, 3 epochs | 0,809 | 0,268 | 0,403 |
| Flux, batch 1024, 3 epochs | 0,795 | 0,274 | 0,408 |
| Flux, batch 10 000, 3 epochs | 0,850 | 0,240 | 0,374 |

**Ici, oui** : avec 3 epochs et des batches de 32 ou 1024, le flux fait aussi bien que `fit`. Les écarts entre lignes mélangent l'effet de la taille de batch et, pour la première, du nombre d'epochs.

Ce n'est pas garanti :
- **Ordre des données.** `fit` mélange les données à chaque epoch, `partial_fit` les prend dans l'ordre reçu. En triant l'entraînement par classe (tous les 0, puis tous les 1), la précision tombe à 0,054 et le F1 à 0,102 : le modèle prédit presque tout en fraude. Des logs triés par date peuvent poser un problème analogue (dérive).
- **Learning rate.** Avec le réglage par défaut (`optimal`), le pas diminue à mesure que les exemples défilent. Les derniers batches corrigent peu le modèle, ce qui freine l'adaptation à un changement tardif.
- **Epochs.** Sur un flux infini, chaque donnée n'est vue qu'une fois.

**Limite du modèle.** L'exactitude de 95,7 % est trompeuse : prédire « jamais de fraude » donnerait déjà environ 94,6 % sur ce jeu de test. Le rappel montre qu'environ 73 % des fraudes sont manquées. En donnant un poids 5 à la classe fraude (`class_weight={0: 1, 1: 5}`), le rappel passe de 0,274 à 0,517, la précision de 0,795 à 0,377 et le F1 de 0,408 à 0,436. Le bon compromis dépend du coût d'une fraude manquée face à celui d'une fausse alerte.

## 3. Scaling

**MinMaxScaler.** Il ramène les valeurs dans un intervalle d'après le minimum et le maximum observés. Sur un flux infini :
- ces bornes ne sont jamais définitives : une nouvelle valeur extrême change l'échelle, et le modèle a appris avec l'ancienne ;
- un seul montant aberrant écrase toutes les autres valeurs dans une petite plage, de façon permanente ;
- avec `fit` appelé batch par batch, chaque batch aurait sa propre échelle. `partial_fit` évite ce dernier point, pas les deux premiers.

**StandardScaler avec `partial_fit`.** La moyenne et la variance sont mises à jour de façon incrémentale et sont, à la précision numérique près, celles des données *déjà vues*. L'approximation vient de là :
- les premiers batches sont normalisés avec des statistiques provisoires, différentes de celles du jeu complet ;
- le modèle a donc appris sur une échelle qui bouge ;
- si la distribution dérive, la moyenne cumulée reflète l'historique et non la situation actuelle ;
- il reste sensible aux valeurs aberrantes, moins brutalement que MinMax.

Dans le code, le scaler apprend pendant la première epoch seulement, puis ses statistiques sont figées. Le refaire à chaque epoch compterait les mêmes données plusieurs fois. Le jeu de test n'est jamais utilisé pour l'ajuster.
