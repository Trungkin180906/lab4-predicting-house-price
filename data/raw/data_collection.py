"""Thu thập dữ liệu Boston Housing từ OpenML và lưu vào data/raw/."""

import logging
from pathlib import Path
import sys
import pandas as pd
from sklearn.datasets import fetch_openml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RAW_DIR = ROOT / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT = RAW_DIR / "BostonHousing_raw.csv"

LOG_DIR = ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("data_collection")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "preprocessing.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


def collect() -> pd.DataFrame:
    """Tải bộ dữ liệu Boston Housing và lưu vào data/raw/BostonHousing_raw.csv."""

    url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"

    logger.info("Đang tải dữ liệu Boston Housing...")

    try:
        df = pd.read_csv(url)

    except Exception as e:
        logger.error(f"Không thể tải dữ liệu: {e}")
        raise RuntimeError("Thu thập dữ liệu thất bại.")

    # Chuẩn hóa tên cột
    df.columns = [c.strip().upper() for c in df.columns]

    # Đổi tên cột mục tiêu
    if "MEDV" not in df.columns:
        if "MEDV" in [c.upper() for c in df.columns]:
            pass
        elif "TARGET" in df.columns:
            df.rename(columns={"TARGET": "MEDV"}, inplace=True)

    # Đảm bảo dữ liệu dạng số
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.to_csv(OUTPUT, index=False)

    logger.info(f"Đã lưu dữ liệu tại: {OUTPUT}")
    logger.info(f"Kích thước: {df.shape[0]} dòng × {df.shape[1]} cột")

    return df


if __name__ == "__main__":
    collect()
