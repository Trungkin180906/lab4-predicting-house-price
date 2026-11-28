"""Random Forest Regression — Wrapper dựa trên scikit-learn để so sánh với MLP."""

import numpy as np
from sklearn.ensemble import RandomForestRegressor


class RandomForestRegressorWrapper:
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 5,
        min_samples_leaf: int = 2,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.n_jobs = n_jobs

        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        self.model.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        return self.model.predict(X)

    def score(self, X, y) -> float:
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        return float(self.model.score(X, y))

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.feature_importances_

    def __repr__(self) -> str:
        return (f"RandomForestRegressorWrapper(n_estimators={self.n_estimators}, "
                f"max_depth={self.max_depth}, n_jobs={self.n_jobs})")


def build_random_forest(
    n_estimators: int = 100,
    max_depth: int | None = None,
    min_samples_split: int = 5,
    min_samples_leaf: int = 2,
    random_state: int = 42,
    n_jobs: int = -1,
) -> RandomForestRegressor:
    """Hàm tiện ích tạo nhanh scikit-learn RandomForestRegressor."""
    return RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
        n_jobs=n_jobs,
    )
