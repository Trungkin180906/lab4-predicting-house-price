"""Decision Tree Regression — Wrapper dựa trên scikit-learn để so sánh với MLP."""

import numpy as np
from sklearn.tree import DecisionTreeRegressor


class DecisionTreeRegressorWrapper:
    """Wrapper cho DecisionTreeRegressor của scikit-learn.
    
    Cấu hình siêu tham số mặc định:
      - max_depth: 5 (giới hạn chiều sâu chống quá khớp)
      - min_samples_split: 5 (số mẫu tối thiểu để chia tách một nút)
      - min_samples_leaf: 3 (số mẫu tối thiểu tại một nút lá)
      - random_state: 42
    """

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_split: int = 5,
        min_samples_leaf: int = 3,
        random_state: int = 42,
    ):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.model = DecisionTreeRegressor(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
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
        return (f"DecisionTreeRegressorWrapper(max_depth={self.max_depth}, "
                f"min_samples_split={self.min_samples_split}, "
                f"min_samples_leaf={self.min_samples_leaf})")


def build_decision_tree(
    max_depth: int = 5,
    min_samples_split: int = 5,
    min_samples_leaf: int = 3,
    random_state: int = 42,
) -> DecisionTreeRegressor:
    """Hàm tiện ích tạo nhanh scikit-learn DecisionTreeRegressor."""
    return DecisionTreeRegressor(
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
