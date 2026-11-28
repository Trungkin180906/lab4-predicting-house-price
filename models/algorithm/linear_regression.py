"""
Linear Regression — tự cài đặt bằng NumPy thuần.

Hai phương pháp:
  1. Phương trình chuẩn (Normal Equation) — nghiệm giải tích, nhanh với N nhỏ.
  2. Gradient Descent — dùng khi N lớn hoặc số đặc trưng rất nhiều.
"""

import numpy as np


class LinearRegressionNumPy:
    """
    Hồi quy tuyến tính tự cài đặt bằng NumPy.

    Mô hình: ŷ = X_b · θ,  trong đó X_b = [1 | X] (thêm cột bias).

    Tham số
    -------
    method : {'normal_equation', 'gradient_descent'}
        Phương pháp giải.
    learning_rate : float
        Tốc độ học (chỉ dùng khi method='gradient_descent').
    epochs : int
        Số vòng lặp (chỉ dùng khi method='gradient_descent').
    verbose : int
        Tần suất in log cho gradient_descent (0 = tắt).

    Thuộc tính sau `fit()`
    ----------------------
    theta_ : ndarray (n_features+1,)
        Vector tham số [bias, w1, w2, ..., wp].
    history : list[float]
        Lịch sử MSE mỗi epoch (gradient_descent).
    """

    def __init__(
        self,
        method: str = "normal_equation",
        learning_rate: float = 0.01,
        epochs: int = 1000,
        verbose: int = 0,
    ):
        if method not in {"normal_equation", "gradient_descent"}:
            raise ValueError("method phải là 'normal_equation' hoặc 'gradient_descent'")
        self.method = method
        self.lr = learning_rate
        self.epochs = epochs
        self.verbose = verbose
        self.theta_: np.ndarray | None = None
        self.history: list[float] = []

    # ------------------------------------------------------------------
    # Tiện ích nội bộ
    # ------------------------------------------------------------------

    @staticmethod
    def _add_bias(X: np.ndarray) -> np.ndarray:
        """Thêm cột 1 vào đầu X → X_b = [1 | X]."""
        return np.c_[np.ones(X.shape[0]), X]

    # ------------------------------------------------------------------
    # Phương trình chuẩn (Normal Equation)
    # ------------------------------------------------------------------

    def _fit_normal_equation(self, X_b: np.ndarray, y: np.ndarray) -> None:
        """
        θ = (X_b^T X_b)^{-1} X_b^T y

        Dùng pinv để tránh lỗi khi ma trận suy biến (singular).
        """
        self.theta_ = np.linalg.pinv(X_b.T @ X_b) @ X_b.T @ y

    # ------------------------------------------------------------------
    # Gradient Descent
    # ------------------------------------------------------------------

    def _fit_gradient_descent(self, X_b: np.ndarray, y: np.ndarray) -> None:
        """
        Mini-batch gradient descent với batch = toàn bộ tập (batch GD).

        Gradient của MSE: dL/dθ = (2/m) · X_b^T (X_b θ - y)
        """
        m = X_b.shape[0]
        self.theta_ = np.zeros(X_b.shape[1])
        self.history = []

        for epoch in range(1, self.epochs + 1):
            y_pred = X_b @ self.theta_
            residual = y_pred - y
            loss = float(np.mean(residual ** 2))
            self.history.append(loss)

            grad = (2.0 / m) * X_b.T @ residual
            self.theta_ -= self.lr * grad

            if self.verbose > 0 and epoch % self.verbose == 0:
                print(f"  GD Epoch {epoch:5d}/{self.epochs}  MSE={loss:.6f}")

    # ------------------------------------------------------------------
    # API công khai
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionNumPy":
        """
        Huấn luyện mô hình.

        Parameters
        ----------
        X : ndarray (n_samples, n_features)
        y : ndarray (n_samples,)
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).ravel()
        X_b = self._add_bias(X)

        if self.method == "normal_equation":
            self._fit_normal_equation(X_b, y)
        else:
            self._fit_gradient_descent(X_b, y)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Trả về giá trị dự đoán ŷ = X_b · θ."""
        if self.theta_ is None:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi fit() trước.")
        X = np.asarray(X, dtype=np.float64)
        return self._add_bias(X) @ self.theta_

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Trả về R² (hệ số xác định)."""
        y = np.asarray(y, dtype=np.float64).ravel()
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1 - ss_res / ss_tot)

    # ------------------------------------------------------------------
    # Lưu / tải
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Lưu theta_ vào file .npz."""
        np.savez_compressed(path, theta=self.theta_,
                            history=np.array(self.history),
                            method=np.array([self.method]))
        print(f"[LinearRegressionNumPy] Mô hình đã lưu tại: {path}.npz")

    @classmethod
    def load(cls, path: str) -> "LinearRegressionNumPy":
        """Tải mô hình từ file .npz."""
        data = np.load(path, allow_pickle=False)
        lr = cls()
        lr.theta_ = data["theta"]
        lr.history = list(data.get("history", []))
        return lr

    # ------------------------------------------------------------------
    # Hệ số
    # ------------------------------------------------------------------

    @property
    def intercept_(self) -> float:
        """Hệ số tự do (bias)."""
        return float(self.theta_[0]) if self.theta_ is not None else 0.0

    @property
    def coef_(self) -> np.ndarray:
        """Hệ số đặc trưng w1..wp."""
        return self.theta_[1:] if self.theta_ is not None else np.array([])

    def __repr__(self) -> str:
        return f"LinearRegressionNumPy(method='{self.method}', lr={self.lr}, epochs={self.epochs})"
