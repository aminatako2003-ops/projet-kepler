"""Préparation des données Kepler pour les modèles de classification."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def preparer_donnees(
    df: pd.DataFrame,
    random_state: int = 42,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series,
]:
    """Nettoie le jeu de données et renvoie train, validation et test (70/15/15).

    Les valeurs manquantes des variables explicatives sont conservées pour être
    imputées ensuite dans le pipeline du modèle, sans fuite entre les jeux.
    """
    cible = "koi_disposition"
    if cible not in df.columns:
        raise ValueError(f"La colonne cible {cible!r} est absente du jeu de données.")

    colonnes_hors_rowid = [col for col in df.columns if col != "rowid"]
    donnees = (
        df.dropna(subset=[cible])
        .drop_duplicates(subset=colonnes_hors_rowid)
        .copy()
    )

    colonnes_vides = donnees.columns[donnees.isna().all()].tolist()
    colonnes_a_exclure = [
        "rowid",
        "kepid",
        "kepoi_name",
        "kepler_name",
        "koi_pdisposition",
        "koi_score",
        "koi_fpflag_nt",
        "koi_fpflag_ss",
        "koi_fpflag_co",
        "koi_fpflag_ec",
        "koi_tce_delivname",
        "ra",
        "dec",
        "koi_time0bk",
        "koi_tce_plnt_num",
        "koi_depth_err2",
        "koi_time0bk_err2",
        "koi_period_err2",
        "koi_duration_err2",
    ]
    donnees = donnees.drop(
        columns=list(dict.fromkeys(colonnes_vides + colonnes_a_exclure)),
        errors="ignore",
    )

    colonnes_numeriques = donnees.select_dtypes(include="number").columns
    donnees[colonnes_numeriques] = donnees[colonnes_numeriques].replace(
        [np.inf, -np.inf], np.nan
    )

    X = donnees.drop(columns=[cible])
    y = donnees[cible]
    colonnes_non_numeriques = X.select_dtypes(exclude="number").columns.tolist()
    if colonnes_non_numeriques:
        raise ValueError(
            "Variables explicatives non numériques après sélection : "
            f"{colonnes_non_numeriques}"
        )

    X_train, X_restant, y_train, y_restant = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=random_state,
        stratify=y,
    )
    X_validation, X_test, y_validation, y_test = train_test_split(
        X_restant,
        y_restant,
        test_size=0.50,
        random_state=random_state,
        stratify=y_restant,
    )

    return (
        X_train,
        X_validation,
        X_test,
        y_train,
        y_validation,
        y_test,
    )


if __name__ == "__main__":
    donnees_brutes = pd.read_csv("cumulative.csv")
    X_train, X_validation, X_test, y_train, y_validation, y_test = (
        preparer_donnees(donnees_brutes)
    )

    for nom, X, y in [
        ("Entraînement", X_train, y_train),
        ("Validation", X_validation, y_validation),
        ("Test", X_test, y_test),
    ]:
        print(f"{nom} : {len(X)} lignes, {X.shape[1]} variables")
        print(y.value_counts(normalize=True).round(3))
