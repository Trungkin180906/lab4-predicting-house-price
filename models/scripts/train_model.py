"""Huấn luyện tất cả các mô hình hồi quy (Linear Regression, MLP, Decision Tree, Random Forest).

Dữ liệu được lấy từ data/processed/ (train.csv, valid.csv, test.csv).
Mô hình đã huấn luyện được lưu vào models/save_model/.
Nhật ký huấn luyện được ghi vào logs/training.log.
"""

import sys
import time
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data" / "processed"
SAVE_DIR = ROOT / "models" / "save_model"
LOG_DIR = ROOT / "logs"

SAVE_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Cấu hình logging
logger = logging.getLogger("train_model")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "training.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

# Import các thuật toán
from models.algorithm.mlp import MLPRegressor
from models.algorithm.linear_regression import LinearRegressionNumPy
from models.algorithm.decision_tree import DecisionTreeRegressorWrapper
from models.algorithm.random_forest import RandomForestRegressorWrapper


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính các chỉ số MSE, RMSE, MAE, R2."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    residual = y_true - y_pred
    mse = float(np.mean(residual ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    ss_res = np.sum(residual ** 2)
    ss_tot = np.sum((y_true - y_true.mean()) ** 2)
    r2 = float(1 - ss_res / ss_tot) if ss_tot != 0 else 0.0
    return {"MSE": round(mse, 4), "RMSE": round(rmse, 4), "MAE": round(mae, 4), "R2": round(r2, 4)}


def load_processed_data():
    """Tải dữ liệu đã tiền xử lý từ data/processed/."""
    train_path = DATA_DIR / "train.csv"
    valid_path = DATA_DIR / "valid.csv"
    test_path = DATA_DIR / "test.csv"

    if not train_path.exists() or not test_path.exists():
        logger.warning("Chưa có đầy đủ dữ liệu tại data/processed/. Đang tiến hành tiền xử lý...")
        from data.script.data_preprocessing import run_preprocessing
        raw_path = ROOT / "data" / "raw" / "BostonHousing_raw.csv"
        cleaned_path = DATA_DIR / "cleaned_data.csv"
        if cleaned_path.exists():
            df = pd.read_csv(cleaned_path)
        elif raw_path.exists():
            df = pd.read_csv(raw_path)
        else:
            from data.raw.data_collection import collect
            df = collect()
        run_preprocessing(df)

    df_train = pd.read_csv(train_path)
    df_valid = pd.read_csv(valid_path) if valid_path.exists() else None
    df_test = pd.read_csv(test_path)

    target_col = "MEDV" if "MEDV" in df_train.columns else df_train.columns[-1]

    X_train = df_train.drop(columns=[target_col])
    y_train = df_train[target_col]

    X_valid = df_valid.drop(columns=[target_col]) if df_valid is not None else None
    y_valid = df_valid[target_col] if df_valid is not None else None

    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    return X_train, y_train, X_valid, y_valid, X_test, y_test


def train_all_models():
    """Huấn luyện toàn bộ 4 mô hình: Linear Regression, MLP, Decision Tree, Random Forest."""
    logger.info("=" * 65)
    logger.info("BẮT ĐẦU HUẤN LUYỆN TOÀN BỘ 4 MÔ HÌNH HỒI QUY — BOSTON HOUSING")
    logger.info("=" * 65)

    X_train, y_train, X_valid, y_valid, X_test, y_test = load_processed_data()
    logger.info(f"Kích thước tập huấn luyện : X_train={X_train.shape}, y_train={y_train.shape}")
    if X_valid is not None:
        logger.info(f"Kích thước tập kiểm tra    : X_valid={X_valid.shape}, y_valid={y_valid.shape}")
    logger.info(f"Kích thước tập kiểm thử   : X_test={X_test.shape}, y_test={y_test.shape}")

    models_dict = {}
    training_summary = []

    # 1. Linear Regression (NumPy thuần - Phương trình chuẩn)
    logger.info("\n--- [1/4] Đang huấn luyện: Linear Regression (NumPy) ---")
    start = time.perf_counter()
    lr = LinearRegressionNumPy(method="normal_equation")
    lr.fit(X_train.values, y_train.values)
    elapsed_lr = time.perf_counter() - start

    lr.save(str(SAVE_DIR / "linear_regression"))
    joblib.dump(lr, SAVE_DIR / "linear_regression.pkl")
    m_lr_train = calculate_metrics(y_train, lr.predict(X_train.values))
    m_lr_test = calculate_metrics(y_test, lr.predict(X_test.values))
    logger.info(f"Linear Regression huấn luyện xong trong {elapsed_lr*1000:.2f} ms | Test RMSE={m_lr_test['RMSE']:.4f}, R2={m_lr_test['R2']:.4f}")
    models_dict["Linear Regression"] = lr
    training_summary.append({"Model": "Linear Regression", "Train_RMSE": m_lr_train["RMSE"], "Test_RMSE": m_lr_test["RMSE"], "Test_R2": m_lr_test["R2"], "Time_s": round(elapsed_lr, 4)})

    # 2. MLP Regressor (NumPy thuần - Adam Optimizer)
    logger.info("\n--- [2/4] Đang huấn luyện: MLP Regressor (NumPy Adam) ---")
    start = time.perf_counter()
    mlp = MLPRegressor(
        hidden_layers=(32, 16),
        learning_rate=0.001,
        epochs=300,
        batch_size=32,
        random_state=42,
        verbose=0,
    )
    val_X = X_valid.values if X_valid is not None else X_test.values
    val_y = y_valid.values if y_valid is not None else y_test.values
    mlp.fit(X_train.values, y_train.values, X_val=val_X, y_val=val_y)
    elapsed_mlp = time.perf_counter() - start

    mlp.save(str(SAVE_DIR / "mlp_regressor"))
    mlp.save(str(SAVE_DIR / "mlp"))
    joblib.dump(mlp, SAVE_DIR / "mlp_regressor.pkl")
    joblib.dump(mlp, SAVE_DIR / "mlp.pkl")
    m_mlp_train = calculate_metrics(y_train, mlp.predict(X_train.values))
    m_mlp_test = calculate_metrics(y_test, mlp.predict(X_test.values))
    logger.info(f"MLP Regressor huấn luyện xong trong {elapsed_mlp:.2f} s | Test RMSE={m_mlp_test['RMSE']:.4f}, R2={m_mlp_test['R2']:.4f}")
    models_dict["MLP"] = mlp
    training_summary.append({"Model": "MLP", "Train_RMSE": m_mlp_train["RMSE"], "Test_RMSE": m_mlp_test["RMSE"], "Test_R2": m_mlp_test["R2"], "Time_s": round(elapsed_mlp, 4)})

    # 3. Decision Tree Regressor (scikit-learn wrapper)
    logger.info("\n--- [3/4] Đang huấn luyện: Decision Tree (scikit-learn) ---")
    start = time.perf_counter()
    dt = DecisionTreeRegressorWrapper(max_depth=5, min_samples_split=5, min_samples_leaf=3, random_state=42)
    dt.fit(X_train.values, y_train.values)
    elapsed_dt = time.perf_counter() - start

    joblib.dump(dt, SAVE_DIR / "decision_tree.pkl")
    joblib.dump(dt, SAVE_DIR / "decisiontree.pkl")
    m_dt_train = calculate_metrics(y_train, dt.predict(X_train.values))
    m_dt_test = calculate_metrics(y_test, dt.predict(X_test.values))
    logger.info(f"Decision Tree huấn luyện xong trong {elapsed_dt*1000:.2f} ms | Test RMSE={m_dt_test['RMSE']:.4f}, R2={m_dt_test['R2']:.4f}")
    models_dict["Decision Tree"] = dt
    training_summary.append({"Model": "Decision Tree", "Train_RMSE": m_dt_train["RMSE"], "Test_RMSE": m_dt_test["RMSE"], "Test_R2": m_dt_test["R2"], "Time_s": round(elapsed_dt, 4)})

    # 4. Random Forest Regressor (scikit-learn wrapper)
    logger.info("\n--- [4/4] Đang huấn luyện: Random Forest (scikit-learn) ---")
    start = time.perf_counter()
    rf = RandomForestRegressorWrapper(n_estimators=100, min_samples_split=5, min_samples_leaf=2, random_state=42, n_jobs=-1)
    rf.fit(X_train.values, y_train.values)
    elapsed_rf = time.perf_counter() - start

    joblib.dump(rf, SAVE_DIR / "random_forest.pkl")
    joblib.dump(rf, SAVE_DIR / "randomforest.pkl")
    m_rf_train = calculate_metrics(y_train, rf.predict(X_train.values))
    m_rf_test = calculate_metrics(y_test, rf.predict(X_test.values))
    logger.info(f"Random Forest huấn luyện xong trong {elapsed_rf:.2f} s | Test RMSE={m_rf_test['RMSE']:.4f}, R2={m_rf_test['R2']:.4f}")
    models_dict["Random Forest"] = rf
    training_summary.append({"Model": "Random Forest", "Train_RMSE": m_rf_train["RMSE"], "Test_RMSE": m_rf_test["RMSE"], "Test_R2": m_rf_test["R2"], "Time_s": round(elapsed_rf, 4)})

    # Chọn mô hình tốt nhất theo Test RMSE (thấp nhất) hoặc R2 (cao nhất)
    best_item = min(training_summary, key=lambda x: x["Test_RMSE"])
    best_name = best_item["Model"]
    best_model = models_dict[best_name]
    joblib.dump(best_model, SAVE_DIR / "best_model.pkl")
    logger.info(f"\n=> Mô hình đạt hiệu năng tốt nhất: {best_name} (Test RMSE = {best_item['Test_RMSE']}, R2 = {best_item['Test_R2']})")
    logger.info(f"=> Đã lưu best_model.pkl tại: {SAVE_DIR / 'best_model.pkl'}")

    summary_df = pd.DataFrame(training_summary)
    logger.info(f"\nBảng tổng kết huấn luyện:\n{summary_df.to_string(index=False)}")
    return models_dict, summary_df


if __name__ == "__main__":
    train_all_models()
