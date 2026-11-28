"""Đánh giá và so sánh toàn diện các mô hình hồi quy trên tập dữ liệu Boston Housing.

Tính toán các chỉ số: MSE, RMSE, MAE, MAPE, R2.
Xuất bảng so sánh ra results/metrics.csv và results/comparison.csv.
Vẽ các biểu đồ phân tích trực quan vào results/figures/.
Ghi log vào logs/evaluation.log.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

import logging
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from models.algorithm.mlp import MLPRegressor
from models.algorithm.linear_regression import LinearRegressionNumPy

FIG_DIR = ROOT / "results" / "figures"
RES_DIR = ROOT / "results"
LOG_DIR = ROOT / "logs"
SAVE_DIR = ROOT / "models" / "save_model"

FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("evaluate")
logger.setLevel(logging.INFO)
if not logger.handlers:
    fmt = logging.Formatter("[%(asctime)s] [%(levelname)s]: %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(LOG_DIR / "evaluation.log", encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> dict:
    """Tính toán các thước đo đánh giá: MSE, RMSE, MAE, MAPE, R2."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    residual = y_true - y_pred
    mse = float(np.mean(residual ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))

    # MAPE với xử lý tránh chia cho 0
    mask = np.abs(y_true) > 1e-6
    if np.sum(mask) > 0:
        mape = float(np.mean(np.abs(residual[mask] / y_true[mask])) * 100)
    else:
        mape = 0.0

    ss_res = np.sum(residual ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot != 0 else 0.0

    return {
        "Model": model_name,
        "MSE": round(mse, 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "MAPE(%)": round(mape, 2),
        "R2": round(r2, 4),
    }


def compare_models(models: dict, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
    """Đánh giá và so sánh tất cả các mô hình, xuất file CSV."""
    rows = []
    X_vals = X_test.values if hasattr(X_test, "values") else X_test

    for name, model in models.items():
        y_pred = model.predict(X_vals)
        metrics = calculate_metrics(y_test, y_pred, name)
        rows.append(metrics)

    df_comp = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    df_comp.to_csv(RES_DIR / "comparison.csv", index=False)
    df_comp.to_csv(RES_DIR / "metrics.csv", index=False)

    logger.info("=" * 65)
    logger.info("BẢNG SO SÁNH HIỆU NĂNG CÁC MÔ HÌNH TRÊN TẬP TEST:")
    logger.info("=" * 65)
    logger.info(f"\n{df_comp.to_string(index=False)}")
    return df_comp


def plot_heatmap(df: pd.DataFrame):
    """Vẽ ma trận hệ số tương quan Pearson giữa các đặc trưng."""
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include="number")
    corr = numeric_df.corr()

    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 8},
        cbar_kws={"shrink": 0.8},
    )
    plt.title("Ma tran tuong quan Pearson giua cac dac trung (Boston Housing)", fontsize=12, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "heatmap.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ ma trận tương quan: {FIG_DIR / 'heatmap.png'}")


def plot_model_comparison_bar(df_compare: pd.DataFrame):
    """Vẽ biểu đồ cột so sánh RMSE, MAE, R2 giữa các mô hình."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    models = df_compare["Model"]

    # 1. RMSE
    bars1 = axes[0].bar(models, df_compare["RMSE"], color=colors[:len(models)], edgecolor="black", width=0.55)
    axes[0].set_title("RMSE ↓ (Càng thấp càng tốt)", fontweight="bold", fontsize=11)
    axes[0].set_ylabel("RMSE ($1000)")
    axes[0].tick_params(axis='x', rotation=25)
    for b in bars1:
        axes[0].text(b.get_x() + b.get_width()/2.0, b.get_height() + 0.05, f"{b.get_height():.2f}", ha='center', va='bottom', fontweight='bold', fontsize=9)
    axes[0].grid(axis='y', linestyle='--', alpha=0.5)

    # 2. MAE
    bars2 = axes[1].bar(models, df_compare["MAE"], color=colors[:len(models)], edgecolor="black", width=0.55)
    axes[1].set_title("MAE ↓ (Càng thấp càng tốt)", fontweight="bold", fontsize=11)
    axes[1].set_ylabel("MAE ($1000)")
    axes[1].tick_params(axis='x', rotation=25)
    for b in bars2:
        axes[1].text(b.get_x() + b.get_width()/2.0, b.get_height() + 0.05, f"{b.get_height():.2f}", ha='center', va='bottom', fontweight='bold', fontsize=9)
    axes[1].grid(axis='y', linestyle='--', alpha=0.5)

    # 3. R2 Score
    bars3 = axes[2].bar(models, df_compare["R2"], color=colors[:len(models)], edgecolor="black", width=0.55)
    axes[2].set_title("R² Score ↑ (Càng cao càng tốt)", fontweight="bold", fontsize=11)
    axes[2].set_ylabel("R²")
    axes[2].set_ylim(0, 1.05)
    axes[2].tick_params(axis='x', rotation=25)
    for b in bars3:
        axes[2].text(b.get_x() + b.get_width()/2.0, b.get_height() + 0.02, f"{b.get_height():.4f}", ha='center', va='bottom', fontweight='bold', fontsize=9)
    axes[2].grid(axis='y', linestyle='--', alpha=0.5)

    plt.suptitle("So sanh hieu nang cac mo hinh hoi quy tren tap Test", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ so sánh mô hình: {FIG_DIR / 'model_comparison.png'}")


def plot_feature_importance(best_model, X_test: pd.DataFrame, y_test: pd.Series):
    """Tính và vẽ tầm quan trọng đặc trưng bằng Permutation Feature Importance."""
    y_arr = np.asarray(y_test, dtype=np.float64).ravel()
    X_vals = X_test.values if hasattr(X_test, "values") else np.asarray(X_test)
    base_preds = best_model.predict(X_vals)
    base_rmse = np.sqrt(np.mean((y_arr - base_preds) ** 2))

    feature_cols = list(X_test.columns) if hasattr(X_test, "columns") else [f"Feature_{i}" for i in range(X_vals.shape[1])]
    np.random.seed(42)
    importances = {}

    for i, col in enumerate(feature_cols):
        X_shuff = X_vals.copy()
        X_shuff[:, i] = np.random.permutation(X_shuff[:, i])
        shuff_rmse = np.sqrt(np.mean((y_arr - best_model.predict(X_shuff)) ** 2))
        importances[col] = max(0.0, float(shuff_rmse - base_rmse))

    imp_series = pd.Series(importances).sort_values(ascending=True)
    top_series = imp_series.tail(10)

    plt.figure(figsize=(9, 6))
    bars = plt.barh(top_series.index, top_series.values, color="#1f77b4", edgecolor="black", height=0.6)
    plt.title("Top 10 dac trung quan trong nhat (Permutation Importance)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Muc tang sai so RMSE khi xao tron dac trung ($1000)", fontsize=10)
    for bar in bars:
        width = bar.get_width()
        plt.text(width + 0.02, bar.get_y() + bar.get_height()/2.0, f"+{width:.3f}", ha='left', va='center', fontsize=9, fontweight='bold')
    plt.xlim(0, max(top_series.values) * 1.2 if max(top_series.values) > 0 else 1.0)
    plt.grid(axis='x', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ feature importance: {FIG_DIR / 'feature_importance.png'}")


def plot_pred_vs_actual(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    """Vẽ biểu đồ phân tán giữa giá trị dự đoán và giá trị thực tế."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()

    plt.figure(figsize=(7.5, 7.5))
    plt.scatter(y_true, y_pred, alpha=0.5, color="#1f77b4", edgecolor="k", s=35, label="Mau du lieu Test")
    min_v = min(np.min(y_true), np.min(y_pred))
    max_v = max(np.max(y_true), np.max(y_pred))
    plt.plot([min_v, max_v], [min_v, max_v], "r--", linewidth=2.2, label="Duong ly tuong (y = x)")

    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 0.0

    textstr = f"$R^2$ = {r2:.4f}\nRMSE = ${rmse:,.2f}k\nMAE = ${mae:,.2f}k"
    props = dict(boxstyle='round,pad=0.6', facecolor='#fff2cc', alpha=0.85, edgecolor='#d6b656')
    plt.gca().text(0.05, 0.93, textstr, transform=plt.gca().transAxes, fontsize=10, verticalalignment='top', bbox=props)

    plt.title(f"Du doan vs Thuc te — {model_name}", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Gia thuc te MEDV ($1000)", fontsize=11)
    plt.ylabel("Gia du doan MEDV ($1000)", fontsize=11)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "prediction_vs_actual.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ prediction vs actual: {FIG_DIR / 'prediction_vs_actual.png'}")


def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    """Vẽ đồ thị phân tán phần dư và phân phối phần dư."""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    res = y_true - y_pred
    std_res = np.std(res)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    # Scatter Residuals vs Fitted
    axes[0].scatter(y_pred, res, alpha=0.45, color="#8c564b", edgecolor="k", s=28)
    axes[0].axhline(y=0, color="red", linestyle="--", linewidth=1.5, label="Phan du = 0")
    axes[0].axhline(y=1.96 * std_res, color="gray", linestyle=":", label=r"$\pm 1.96\sigma$ (95% CI)")
    axes[0].axhline(y=-1.96 * std_res, color="gray", linestyle=":")
    axes[0].set_title("Bieu do phan tan phan du (Residual vs Fitted)", fontweight="bold", fontsize=11)
    axes[0].set_xlabel("Gia tri du doan ($1000)", fontsize=10)
    axes[0].set_ylabel("Phan du: y_true - y_pred ($1000)", fontsize=10)
    axes[0].legend(loc="upper right", fontsize=9)
    axes[0].grid(True, linestyle="--", alpha=0.4)

    # Histogram KDE Residuals
    sns.histplot(res, kde=True, bins=25, ax=axes[1], color="#2ca02c", edgecolor="black")
    axes[1].axvline(x=0, color="red", linestyle="--", linewidth=1.5)
    axes[1].set_title(f"Phan phoi phan du (Mean={np.mean(res):.2f}, Std={std_res:.2f})", fontweight="bold", fontsize=11)
    axes[1].set_xlabel("Phan du sai so ($1000)", fontsize=10)
    axes[1].set_ylabel("So luong mau", fontsize=10)
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(f"Phan tich phan du — {model_name}", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residual_plot.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ phân tích phần dư: {FIG_DIR / 'residual_plot.png'}")


def plot_distribution_comparison(y_true: np.ndarray, y_pred: np.ndarray, model_name: str):
    """So sánh đường phân phối xác suất mật độ giữa thực tế và dự đoán."""
    plt.figure(figsize=(8.5, 5))
    sns.kdeplot(y_true, label="Gia nha thuc te (Actual)", color="#1f77b4", fill=True, alpha=0.3, linewidth=2)
    sns.kdeplot(y_pred, label=f"Gia nha du doan ({model_name})", color="#ff7f0e", fill=True, alpha=0.3, linewidth=2)
    plt.title(f"So sanh mat do phan phoi Thuc te vs Du doan ({model_name})", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("MEDV ($1000)", fontsize=10)
    plt.ylabel("Mat do xac suat (Density)", fontsize=10)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "distribution_comparison.png", dpi=200)
    plt.close()
    logger.info(f"Đã lưu biểu đồ phân phối: {FIG_DIR / 'distribution_comparison.png'}")


def load_all_models() -> dict:
    """Tải tất cả các mô hình đã lưu từ models/save_model/."""
    models = {}

    # 1. Linear Regression
    lr_npz = SAVE_DIR / "linear_regression.npz"
    lr_pkl = SAVE_DIR / "linear_regression.pkl"
    if lr_npz.exists():
        models["Linear Regression"] = LinearRegressionNumPy.load(str(lr_npz))
    elif lr_pkl.exists():
        models["Linear Regression"] = joblib.load(lr_pkl)

    # 2. MLP Regressor
    mlp_npz = SAVE_DIR / "mlp_regressor.npz"
    mlp_pkl = SAVE_DIR / "mlp.pkl"
    if mlp_npz.exists():
        models["MLP Regressor"] = MLPRegressor.load(str(mlp_npz))
    elif mlp_pkl.exists():
        models["MLP Regressor"] = joblib.load(mlp_pkl)

    # 3. Decision Tree
    for dt_name in ["decision_tree.pkl", "decisiontree.pkl"]:
        dt_path = SAVE_DIR / dt_name
        if dt_path.exists():
            models["Decision Tree"] = joblib.load(dt_path)
            break

    # 4. Random Forest
    for rf_name in ["random_forest.pkl", "randomforest.pkl"]:
        rf_path = SAVE_DIR / rf_name
        if rf_path.exists():
            models["Random Forest"] = joblib.load(rf_path)
            break

    return models


def run_evaluation():
    """Hàm chạy toàn bộ quá trình đánh giá mô hình."""
    logger.info("=" * 65)
    logger.info("BẮT ĐẦU ĐÁNH GIÁ MÔ HÌNH HỒI QUY — BOSTON HOUSING")
    logger.info("=" * 65)

    test_path = ROOT / "data" / "processed" / "test.csv"
    if not test_path.exists():
        logger.error(f"Không tìm thấy file {test_path}! Đang tự động chạy preprocessing & training...")
        from models.scripts.train_model import train_all_models
        train_all_models()

    df_test = pd.read_csv(test_path)
    target_col = "MEDV" if "MEDV" in df_test.columns else df_test.columns[-1]
    X_test = df_test.drop(columns=[target_col])
    y_test = df_test[target_col]

    models = load_all_models()
    if not models:
        logger.warning("Chưa có mô hình nào được lưu trong models/save_model/. Đang tiến hành huấn luyện...")
        from models.scripts.train_model import train_all_models
        models, _ = train_all_models()

    # Bảng so sánh
    df_compare = compare_models(models, X_test, y_test)

    # Vẽ ma trận tương quan và so sánh mô hình
    plot_heatmap(df_test)
    plot_model_comparison_bar(df_compare)

    # Lấy mô hình tốt nhất
    best_name = df_compare.iloc[0]["Model"]
    best_model = models[best_name]
    y_pred_best = best_model.predict(X_test.values)

    # Vẽ các biểu đồ chi tiết cho mô hình tốt nhất
    plot_feature_importance(best_model, X_test, y_test)
    plot_pred_vs_actual(y_test, y_pred_best, best_name)
    plot_residuals(y_test, y_pred_best, best_name)
    plot_distribution_comparison(y_test, y_pred_best, best_name)

    # Lưu best_model.pkl
    joblib.dump(best_model, SAVE_DIR / "best_model.pkl")
    logger.info(f"\n=> Đánh giá hoàn tất! Mô hình xuất sắc nhất: {best_name}")
    logger.info(f"=> Kết quả số liệu đã lưu vào: {RES_DIR}")
    logger.info(f"=> Các biểu đồ báo cáo đã lưu vào: {FIG_DIR}")
    return df_compare


if __name__ == "__main__":
    run_evaluation()
