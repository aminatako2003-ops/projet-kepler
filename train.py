"""Entraînement et optimisation des hyperparamètres des modèles."""

from typing import Any

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.model_selection import GridSearchCV, StratifiedKFold


def optimiser_parametres(
    pipeline: BaseEstimator,
    param_grid: dict[str, Any] | list[dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    scoring: str | dict[str, Any] = "f1_macro",
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
    n_jobs: int | None = -1,
    refit: bool | str = True,
    verbose: int = 2,
    return_train_score: bool = False,
) -> GridSearchCV:
    """Optimise un pipeline par validation croisée stratifiée.

    Renvoie la recherche ajustée, qui expose notamment ``best_estimator_``,
    ``best_params_`` et ``best_score_``. ``scoring`` accepte plusieurs métriques
    sous forme de dictionnaire ; ``refit`` indique alors celle à optimiser.
    """
    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )
    recherche = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=n_jobs,
        refit=refit,
        verbose=verbose,
        return_train_score=return_train_score,
    )
    recherche.fit(X_train, y_train)
    return recherche
