"""
Multi-Layer Perceptron (MLP) Regression — tự cài đặt bằng NumPy thuần.

Kiến trúc: Input → Dense(32, ReLU) → Dense(16, ReLU) → Dense(1, Linear)
Optimizer : Adam (Adaptive Moment Estimation)
Loss      : Mean Squared Error (MSE)
"""

import numpy as np


# ---------------------------------------------------------------------------
# Hàm kích hoạt
# ---------------------------------------------------------------------------

def relu(z: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit: max(0, z)."""
    return np.maximum(0.0, z)


def relu_deriv(z: np.ndarray) -> np.ndarray:
    """Đạo hàm của ReLU theo z (pre-activation)."""
    return (z > 0).astype(np.float64)


# ---------------------------------------------------------------------------
# Lớp Dense
# ---------------------------------------------------------------------------

class Dense:
    """Một lớp fully-connected với tùy chọn kích hoạt ReLU hoặc tuyến tính."""

    def __init__(self, in_features: int, out_features: int,
                 activation: str = "relu", random_state: int = 42):
        rng = np.random.default_rng(random_state)
        # He initialization: phù hợp với ReLU
        scale = np.sqrt(2.0 / in_features)
        self.W = rng.normal(0.0, scale, (in_features, out_features))
        self.b = np.zeros((1, out_features))
        self.activation = activation

        # Cache cho backprop
        self.A_in: np.ndarray | None = None   # đầu vào lớp (activation trước)
        self.Z: np.ndarray | None = None       # pre-activation = A_in @ W + b

    # -- forward --
    def forward(self, A_in: np.ndarray) -> np.ndarray:
        self.A_in = A_in
        self.Z = A_in @ self.W + self.b
        if self.activation == "relu":
            return relu(self.Z)
        return self.Z  # linear

    # -- backward --
    def backward(self, dA_out: np.ndarray) -> np.ndarray:
        """
        Nhận gradient dL/dA_out, trả về dL/dA_in.
        Cũng lưu dW, db để optimizer cập nhật.
        """
        m = dA_out.shape[0]
        if self.activation == "relu":
            dZ = dA_out * relu_deriv(self.Z)
        else:
            dZ = dA_out          # đạo hàm của linear = 1

        self.dW = self.A_in.T @ dZ / m
        self.db = dZ.sum(axis=0, keepdims=True) / m
        dA_in = dZ @ self.W.T
        return dA_in


# ---------------------------------------------------------------------------
# Adam Optimizer state cho một tham số
# ---------------------------------------------------------------------------

class AdamState:
    """Lưu trạng thái moment bậc 1 và bậc 2 của Adam cho một tensor."""

    def __init__(self, shape: tuple, beta1: float = 0.9,
                 beta2: float = 0.999, epsilon: float = 1e-8):
        self.m = np.zeros(shape)
        self.v = np.zeros(shape)
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.t = 0

    def update(self, param: np.ndarray, grad: np.ndarray,
               lr: float) -> np.ndarray:
        """Tính và áp dụng bước Adam, trả về tham số sau cập nhật."""
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** self.t)
        v_hat = self.v / (1 - self.beta2 ** self.t)
        return param - lr * m_hat / (np.sqrt(v_hat) + self.epsilon)


# ---------------------------------------------------------------------------
# MLPRegressor
# ---------------------------------------------------------------------------

class MLPRegressor:
    """
    Mạng nơ-ron nhiều lớp cho bài toán hồi quy, tự cài đặt bằng NumPy.

    Tham số
    -------
    hidden_layers : tuple
        Số nơ-ron mỗi lớp ẩn, ví dụ (32, 16).
    learning_rate : float
        Tốc độ học (learning rate) cho Adam.
    epochs : int
        Số vòng lặp qua toàn bộ tập dữ liệu.
    batch_size : int
        Số mẫu mỗi mini-batch.
    random_state : int
        Hạt giống ngẫu nhiên (tái lập kết quả).
    beta1, beta2, epsilon : float
        Siêu tham số Adam.
    verbose : int
        Tần suất in log (0 = tắt, >0 = in mỗi `verbose` epoch).

    Thuộc tính sau `fit()`
    ----------------------
    history : dict
        Lịch sử train_loss (và val_loss nếu có validation data).
    layers : list[Dense]
        Các lớp Dense của mạng.
    """

    def __init__(
        self,
        hidden_layers: tuple = (32, 16),
        learning_rate: float = 0.001,
        epochs: int = 200,
        batch_size: int = 32,
        random_state: int = 42,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        verbose: int = 50,
    ):
        self.hidden_layers = hidden_layers
        self.lr = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.random_state = random_state
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.verbose = verbose

        self.layers: list[Dense] = []
        self.adam_W: list[AdamState] = []
        self.adam_b: list[AdamState] = []
        self.history: dict = {"train_loss": [], "val_loss": []}

    # ------------------------------------------------------------------
    # Xây dựng kiến trúc
    # ------------------------------------------------------------------

    def _build(self, n_features: int) -> None:
        """Tạo các lớp Dense và trạng thái Adam."""
        dims = [n_features] + list(self.hidden_layers) + [1]
        self.layers = []
        self.adam_W = []
        self.adam_b = []

        for i in range(len(dims) - 1):
            act = "relu" if i < len(dims) - 2 else "linear"
            layer = Dense(dims[i], dims[i + 1], activation=act,
                          random_state=self.random_state + i)
            self.layers.append(layer)
            self.adam_W.append(
                AdamState(layer.W.shape, self.beta1, self.beta2, self.epsilon)
            )
            self.adam_b.append(
                AdamState(layer.b.shape, self.beta1, self.beta2, self.epsilon)
            )

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward(self, X: np.ndarray) -> np.ndarray:
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A  # (m, 1)

    # ------------------------------------------------------------------
    # Backprop + Adam update
    # ------------------------------------------------------------------

    def _backward_and_update(self, y_pred: np.ndarray,
                              y_true: np.ndarray) -> None:
        """Tính gradient qua MSE loss và cập nhật tham số bằng Adam."""
        # dL/dA_out = 2*(y_pred - y_true) / m  (nhưng /m đã xử lý trong Dense)
        dA = 2.0 * (y_pred - y_true)
        for i in reversed(range(len(self.layers))):
            dA = self.layers[i].backward(dA)
            self.layers[i].W = self.adam_W[i].update(
                self.layers[i].W, self.layers[i].dW, self.lr
            )
            self.layers[i].b = self.adam_b[i].update(
                self.layers[i].b, self.layers[i].db, self.lr
            )

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(self, X: np.ndarray, y: np.ndarray,
            X_val: np.ndarray | None = None,
            y_val: np.ndarray | None = None) -> "MLPRegressor":
        """
        Huấn luyện MLP trên tập (X, y).

        Parameters
        ----------
        X : ndarray (n_samples, n_features)
        y : ndarray (n_samples,) hoặc (n_samples, 1)
        X_val, y_val : tùy chọn — dùng để theo dõi val_loss
        """
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64).reshape(-1, 1)

        n_samples, n_features = X.shape
        self._build(n_features)
        self.history = {"train_loss": [], "val_loss": []}

        rng = np.random.default_rng(self.random_state)

        for epoch in range(1, self.epochs + 1):
            # Xáo trộn dữ liệu mỗi epoch
            idx = rng.permutation(n_samples)
            X_shuf, y_shuf = X[idx], y[idx]

            epoch_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, self.batch_size):
                Xb = X_shuf[start: start + self.batch_size]
                yb = y_shuf[start: start + self.batch_size]

                y_pred = self._forward(Xb)
                batch_loss = float(np.mean((y_pred - yb) ** 2))
                epoch_loss += batch_loss
                n_batches += 1

                self._backward_and_update(y_pred, yb)

            train_loss = epoch_loss / n_batches
            self.history["train_loss"].append(train_loss)

            if X_val is not None and y_val is not None:
                y_vp = self.predict(X_val)
                val_loss = float(
                    np.mean((y_vp - np.asarray(y_val, dtype=np.float64)) ** 2)
                )
                self.history["val_loss"].append(val_loss)

            if self.verbose > 0 and epoch % self.verbose == 0:
                val_str = ""
                if self.history["val_loss"]:
                    val_str = f"  val_loss={self.history['val_loss'][-1]:.4f}"
                print(f"Epoch {epoch:4d}/{self.epochs}  "
                      f"train_loss={train_loss:.4f}{val_str}")

        return self

    # ------------------------------------------------------------------
    # Predict / Score
    # ------------------------------------------------------------------

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán giá trị liên tục cho ma trận X."""
        X = np.asarray(X, dtype=np.float64)
        return self._forward(X).ravel()

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Trả về R² (hệ số xác định)."""
        y = np.asarray(y, dtype=np.float64)
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - y.mean()) ** 2)
        return float(1 - ss_res / ss_tot)

    # ------------------------------------------------------------------
    # Lưu / tải mô hình
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """Lưu tham số mô hình vào file .npz."""
        arrays = {}
        for i, layer in enumerate(self.layers):
            arrays[f"W_{i}"] = layer.W
            arrays[f"b_{i}"] = layer.b
        arrays["hidden_layers"] = np.array(self.hidden_layers)
        arrays["train_loss"] = np.array(self.history["train_loss"])
        if self.history["val_loss"]:
            arrays["val_loss"] = np.array(self.history["val_loss"])
        np.savez_compressed(path, **arrays)
        print(f"[MLPRegressor] Mô hình đã lưu tại: {path}.npz")

    @classmethod
    def load(cls, path: str) -> "MLPRegressor":
        """Tải mô hình từ file .npz."""
        data = np.load(path, allow_pickle=False)
        hidden_layers = tuple(int(x) for x in data["hidden_layers"])
        mlp = cls(hidden_layers=hidden_layers)
        mlp.layers = []
        i = 0
        while f"W_{i}" in data:
            W = data[f"W_{i}"]
            b = data[f"b_{i}"]
            act = "relu" if i < len(hidden_layers) else "linear"
            layer = Dense(W.shape[0], W.shape[1], activation=act)
            layer.W = W
            layer.b = b
            mlp.layers.append(layer)
            i += 1
        mlp.history["train_loss"] = list(data.get("train_loss", []))
        mlp.history["val_loss"] = list(data.get("val_loss", []))
        return mlp

    def __repr__(self) -> str:
        dims = " → ".join(
            [str(l.W.shape[0]) for l in self.layers] +
            [str(self.layers[-1].W.shape[1])]
        ) if self.layers else "chưa xây dựng"
        return (f"MLPRegressor(layers={dims}, lr={self.lr}, "
                f"epochs={self.epochs}, batch_size={self.batch_size})")
