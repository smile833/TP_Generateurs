"""TP : Générateurs, itération et apprentissage Out-of-Core."""

import csv
import os
from itertools import islice

import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler

FICHIER = "massive_transactions.csv"


# --- Partie 0 : préparation des données (fournie) ----------------------------
def generer_donnees(file_path=FICHIER):
    X, y = make_classification(n_samples=500000, n_features=20, n_informative=10,
                               n_classes=2, weights=[0.95, 0.05], random_state=42)
    df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(20)])
    df["target"] = y
    df.to_csv(file_path, index=False)
    print(f"Données générées : {file_path}")


# --- Partie 1 : générateur de flux --------------------------------------------
def stream_csv(file_path):
    """Génère (X_row, y_row) ligne par ligne depuis un fichier CSV."""
    with open(file_path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # saute l'en-tête
        for row in reader:
            x = np.array(row[:-1], dtype=np.float64)
            y = int(row[-1])
            yield x, y


# --- Partie 2 : batching ------------------------------------------------------
def batch_generator(iterator, batch_size=32):
    """Regroupe un itérable de (x, y) en batches (X_batch, y_batch).

    Le dernier batch peut être plus petit : il n'est pas ignoré.
    """
    if batch_size < 1:
        raise ValueError("batch_size doit être >= 1")
    iterator = iter(iterator)  # accepte aussi une liste ou tout autre itérable
    while True:
        batch = list(islice(iterator, batch_size))
        if not batch:
            return
        X, y = zip(*batch)
        yield np.stack(X), np.array(y)


# --- Partie 4 : filtrage paresseux --------------------------------------------
def est_valide(ligne):
    x, _ = ligne
    return x[0] != 0


def filtrer(source):
    """Ne laisse passer que les transactions valides (feat_0 != 0)."""
    return (ligne for ligne in source if est_valide(ligne))


# Découpage train/test à la volée : une ligne sur 5 est réservée au test.
def flux_train(file_path):
    return (l for i, l in enumerate(stream_csv(file_path)) if i % 5 != 0)


def flux_test(file_path):
    return (l for i, l in enumerate(stream_csv(file_path)) if i % 5 == 0)


# --- Partie 3 : entraînement --------------------------------------------------
def train_streaming_model(file_path, epochs=3, batch_size=1024, source=flux_train):
    model = SGDClassifier(loss="log_loss", random_state=42)
    scaler = StandardScaler()
    classes = np.array([0, 1])
    first_batch = True

    for epoch in range(epochs):
        # Un générateur s'épuise : il faut en recréer un à chaque epoch.
        flux = filtrer(source(file_path))
        n = 0
        for X, y in batch_generator(flux, batch_size):
            if epoch == 0:  # les statistiques ne sont apprises qu'une fois
                scaler.partial_fit(X)
            X_scaled = scaler.transform(X)
            if first_batch:
                model.partial_fit(X_scaled, y, classes=classes)
                first_batch = False
            else:
                model.partial_fit(X_scaled, y)
            n += len(y)
        print(f"Epoch {epoch + 1}/{epochs} : {n} lignes")

    return model, scaler


def evaluer(model, scaler, file_path, batch_size=4096):
    """Évalue sur le jeu de test, lui aussi lu par batches."""
    y_vrai, y_pred = [], []
    for X, y in batch_generator(filtrer(flux_test(file_path)), batch_size):
        y_vrai.append(y)
        y_pred.append(model.predict(scaler.transform(X)))
    print(classification_report(np.concatenate(y_vrai), np.concatenate(y_pred), digits=3))


if __name__ == "__main__":
    if not os.path.exists(FICHIER):
        generer_donnees()
    model, scaler = train_streaming_model(FICHIER)
    evaluer(model, scaler, FICHIER)
