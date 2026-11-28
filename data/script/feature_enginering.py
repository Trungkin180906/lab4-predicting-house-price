"""Kỹ nghệ đặc trưng (Feature Engineering) cho tập dữ liệu Boston Housing."""

import logging
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LOG_DIR = ROOT / "logs"
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_DIR = ROOT / "data" / "raw"

LOG_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("feature_engineering")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "preprocessing.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


def run_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo các đặc trưng phi tuyến tính và tương tác từ dữ liệu gốc Boston Housing:
    1. RM^2       : Số phòng bình phương (mối quan hệ phi tuyến với giá nhà)
    2. LSTAT^2    : Tỷ lệ dân số thu nhập thấp bình phương
    3. RM*LSTAT   : Tương tác giữa số lượng phòng và tầng lớp dân cư
    4. log(DIS)   : Logarit khoảng cách tới các trung tâm việc làm (giảm độ lệch phải)
    5. log(CRIM)  : Logarit tỷ lệ tội phạm (phân phối lệch mạnh sang phải)
    """
    logger.info("=" * 60)
    logger.info("BẮT ĐẦU QUY TRÌNH KỸ NGHỆ ĐẶC TRƯNG (FEATURE ENGINEERING)")
    logger.info("=" * 60)

    df = df.copy()
    df.columns = [c.strip().upper() for c in df.columns]

    # Kiểm tra các cột cần thiết
    required_cols = ["RM", "LSTAT", "DIS", "CRIM"]
    missing_required = [c for c in required_cols if c not in df.columns]
    if missing_required:
        raise ValueError(f"Thiếu các cột cần thiết cho feature engineering: {missing_required}")

    # 1. Đặc trưng bậc 2 (Polynomial Features)
    df["RM2"] = df["RM"] ** 2
    logger.info("Đã tạo đặc trưng: RM2 (RM^2)")

    df["LSTAT2"] = df["LSTAT"] ** 2
    logger.info("Đã tạo đặc trưng: LSTAT2 (LSTAT^2)")

    # 2. Đặc trưng tương tác (Interaction Term)
    df["RM_x_LSTAT"] = df["RM"] * df["LSTAT"]
    logger.info("Đã tạo đặc trưng tương tác: RM_x_LSTAT (RM * LSTAT)")

    # 3. Phép biến đổi Logarit (Log Transformation cho phân phối lệch)
    df["LOG_DIS"] = np.log1p(df["DIS"].clip(lower=0))
    logger.info("Đã tạo đặc trưng biến đổi log: LOG_DIS = log(1 + DIS)")

    df["LOG_CRIM"] = np.log1p(df["CRIM"].clip(lower=0))
    logger.info("Đã tạo đặc trưng biến đổi log: LOG_CRIM = log(1 + CRIM)")

    # Đưa cột mục tiêu MEDV về cuối nếu có
    if "MEDV" in df.columns:
        medv_col = df.pop("MEDV")
        df["MEDV"] = medv_col

    output_path = PROCESSED_DIR / "cleaned_data.csv"
    df.to_csv(output_path, index=False)
    logger.info(f"Đã lưu dữ liệu sau kỹ nghệ đặc trưng vào: {output_path} ({df.shape[0]} dòng, {df.shape[1]} cột)")
    logger.info(f"Danh sách đặc trưng: {list(df.columns)}")

    return df


if __name__ == "__main__":
    raw_path = RAW_DIR / "BostonHousing_raw.csv"
    if not raw_path.exists():
        logger.warning(f"Chưa có tệp {raw_path}. Đang tiến hành tải về...")
        from data.raw.data_collection import collect
        collect()

    df_raw = pd.read_csv(raw_path)
    df_engineered = run_feature_engineering(df_raw)
