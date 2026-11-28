"""Tiền xử lý dữ liệu Boston Housing — StandardScaler bằng NumPy thuần và chia tập Train/Valid/Test."""

import logging
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / "logs"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"
SAVE_MODEL_DIR = ROOT / "models" / "save_model"

LOG_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
SAVE_MODEL_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("data_preprocessing")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "preprocessing.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


class StandardScalerNumPy:
    """Chuẩn hoá đặc trưng về trung bình 0, độ lệch chuẩn 1 bằng NumPy thuần.
    
    Công thức: z = (x - mean) / std
    """

    def __init__(self):
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalerNumPy":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = np.nanmean(X, axis=0)
        self.std_ = np.nanstd(X, axis=0)
        # Tránh chia cho 0 khi đặc trưng có độ biến thiên bằng 0
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScalerNumPy chưa được fit. Hãy gọi fit() trước.")
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScalerNumPy chưa được fit.")
        X_scaled = np.asarray(X_scaled, dtype=np.float64)
        return X_scaled * self.std_ + self.mean_


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Xử lý giá trị bị khuyết bằng median của từng cột số."""
    df_clean = df.copy()
    missing_counts = df_clean.isnull().sum()
    total_missing = int(missing_counts.sum())
    if total_missing > 0:
        logger.info(f"Phát hiện {total_missing} giá trị khuyết. Đang điền bằng median...")
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                median_val = df_clean[col].median()
                df_clean[col] = df_clean[col].fillna(median_val)
                logger.info(f"  - Cột {col}: điền {missing_counts[col]} ô khuyết bằng {median_val:.4f}")
    else:
        logger.info("Không có giá trị khuyết (NaN) trong tập dữ liệu.")
    return df_clean


def run_preprocessing(df: pd.DataFrame, target_col: str = "MEDV"):
    """Thực hiện toàn bộ quy trình tiền xử lý:
    1. Chuẩn hóa tên cột
    2. Điền khuyết dữ liệu
    3. Phân chia Train / Valid / Test (70% / 15% / 15%)
    4. Chuẩn hóa đặc trưng bằng StandardScalerNumPy (chỉ fit trên Train)
    5. Lưu các file CSV và scaler parameters
    """
    logger.info("=" * 60)
    logger.info("BẮT ĐẦU QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU (DATA PREPROCESSING)")
    logger.info("=" * 60)

    df = df.copy()
    df.columns = [c.strip().upper() for c in df.columns]
    target_col = target_col.strip().upper()

    if target_col not in df.columns:
        raise ValueError(f"Không tìm thấy cột mục tiêu '{target_col}' trong DataFrame.")

    # 1. Xử lý missing values
    df = handle_missing_values(df)

    # 2. Phân chia đặc trưng và nhãn mục tiêu
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = list(X.columns)

    logger.info(f"Tổng số mẫu: {len(df)}, số đặc trưng: {len(feature_names)}")

    # 3. Chia tập dữ liệu 70% Train, 15% Valid, 15% Test
    # Bước 1: Tách Test 15% (còn lại 85% cho Train + Valid)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42
    )
    # Bước 2: Tách Valid từ Train+Valid (0.15 / 0.85 ≈ 0.1764706)
    valid_ratio_in_train_val = 0.15 / 0.85
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_val, y_train_val, test_size=valid_ratio_in_train_val, random_state=42
    )

    logger.info(f"Phân chia tập dữ liệu: Train={len(X_train)} (70%), Valid={len(X_valid)} (15%), Test={len(X_test)} (15%)")

    # 4. Chuẩn hoá bằng StandardScalerNumPy (FIT CHỈ TRÊN TẬP TRAIN)
    scaler = StandardScalerNumPy()
    X_train_scaled = scaler.fit_transform(X_train.values)
    X_valid_scaled = scaler.transform(X_valid.values)
    X_test_scaled = scaler.transform(X_test.values)

    # Tạo lại DataFrame với cột chuẩn hoá và ghép với cột mục tiêu
    df_train = pd.DataFrame(X_train_scaled, columns=feature_names, index=X_train.index)
    df_train[target_col] = y_train.values

    df_valid = pd.DataFrame(X_valid_scaled, columns=feature_names, index=X_valid.index)
    df_valid[target_col] = y_valid.values

    df_test = pd.DataFrame(X_test_scaled, columns=feature_names, index=X_test.index)
    df_test[target_col] = y_test.values

    # 5. Lưu ra các tệp CSV tại data/processed/
    df_train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    df_valid.to_csv(PROCESSED_DIR / "valid.csv", index=False)
    df_test.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Lưu tham số scaler
    np.savez_compressed(
        SAVE_MODEL_DIR / "scaler.npz",
        mean=scaler.mean_,
        std=scaler.std_,
        scale=scaler.std_,
        feature_names=np.array(feature_names),
    )

    logger.info(f"Đã lưu train.csv  -> {PROCESSED_DIR / 'train.csv'} ({df_train.shape})")
    logger.info(f"Đã lưu valid.csv  -> {PROCESSED_DIR / 'valid.csv'} ({df_valid.shape})")
    logger.info(f"Đã lưu test.csv   -> {PROCESSED_DIR / 'test.csv'} ({df_test.shape})")
    logger.info(f"Đã lưu scaler.npz -> {SAVE_MODEL_DIR / 'scaler.npz'}")
    logger.info("Hoàn tất tiền xử lý dữ liệu.")

    return df_train, df_valid, df_test, scaler


if __name__ == "__main__":
    cleaned_csv = PROCESSED_DIR / "cleaned_data.csv"
    raw_csv = RAW_DIR / "BostonHousing_raw.csv"

    if cleaned_csv.exists():
        logger.info(f"Đọc dữ liệu đã qua Feature Engineering từ: {cleaned_csv}")
        df = pd.read_csv(cleaned_csv)
    elif raw_csv.exists():
        logger.info(f"Đọc dữ liệu thô từ: {raw_csv}")
        df = pd.read_csv(raw_csv)
    else:
        logger.warning(f"Chưa tìm thấy {raw_csv}. Thử tải từ OpenML...")
        from data.raw.data_collection import collect
        collect()
        df = pd.read_csv(raw_csv)

    run_preprocessing(df)
