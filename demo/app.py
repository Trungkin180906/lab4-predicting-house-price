"""Giao diện Demo Streamlit – Dự đoán giá nhà Boston Housing."""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.algorithm.mlp import MLPRegressor
from models.algorithm.linear_regression import LinearRegressionNumPy

SAVE_DIR = ROOT / "models" / "save_model"
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"


@st.cache_resource
def load_models():
    models = {}
    best_path = SAVE_DIR / "best_model.pkl"
    if best_path.exists():
        models["Best Model"] = joblib.load(best_path)

    mlp_npz = SAVE_DIR / "mlp_regressor.npz"
    if mlp_npz.exists():
        models["MLP Regressor"] = MLPRegressor.load(str(mlp_npz))

    lr_npz = SAVE_DIR / "linear_regression.npz"
    if lr_npz.exists():
        models["Linear Regression"] = LinearRegressionNumPy.load(str(lr_npz))

    dt_pkl = SAVE_DIR / "decision_tree.pkl"
    if dt_pkl.exists():
        models["Decision Tree"] = joblib.load(dt_pkl)

    rf_pkl = SAVE_DIR / "random_forest.pkl"
    if rf_pkl.exists():
        models["Random Forest"] = joblib.load(rf_pkl)

    return models


@st.cache_data
def load_data():
    test_df = pd.read_csv(TEST_PATH) if TEST_PATH.exists() else None
    train_df = pd.read_csv(TRAIN_PATH) if TRAIN_PATH.exists() else None
    return test_df, train_df


def render_test_tab(models, test_df):
    st.subheader("So sánh dự đoán trên tập dữ liệu Test")
    if test_df is None:
        st.warning("Chưa tìm thấy data/processed/test.csv. Hãy chạy data_preprocessing.py trước.")
        return

    target_col = "MEDV" if "MEDV" in test_df.columns else test_df.columns[-1]
    n_samples = st.slider("Số lượng mẫu hiển thị:", 5, min(50, len(test_df)), 10)
    samples = test_df.head(n_samples)
    actuals = samples[target_col].values
    X_vals = samples.drop(columns=[target_col]).values

    results = {"Mẫu #": [f"#{i+1}" for i in range(n_samples)], "Giá thực tế ($1000)": [f"${a:.2f}k" for a in actuals]}

    for name, model in models.items():
        preds = model.predict(X_vals)
        results[f"Dự đoán ({name})"] = [f"${float(p):.2f}k" for p in preds]

    st.dataframe(pd.DataFrame(results), use_container_width=True)


def render_custom_tab(models, train_df):
    st.subheader("Nhập thông số ngôi nhà để dự đoán giá")
    c1, c2 = st.columns(2)
    with c1:
        crim = st.number_input("CRIM (Tỷ lệ tội phạm):", 0.0, 100.0, 0.03, 0.01)
        zn = st.number_input("ZN (Tỷ lệ đất ở > 25,000 sq.ft):", 0.0, 100.0, 12.5, 1.0)
        indus = st.number_input("INDUS (Tỷ lệ đất phi bán lẻ):", 0.0, 30.0, 7.8, 0.5)
        chas = st.selectbox("CHAS (Giáp sông Charles):", [0, 1], index=0)
        nox = st.number_input("NOX (Nồng độ oxit nitric ppm):", 0.3, 0.9, 0.5, 0.02)
        rm = st.number_input("RM (Số phòng trung bình mỗi căn hộ):", 3.0, 9.0, 6.2, 0.1)
        age = st.number_input("AGE (Tỷ lệ nhà xây trước 1940):", 0.0, 100.0, 65.0, 5.0)

    with c2:
        dis = st.number_input("DIS (Khoảng cách tới trung tâm việc làm):", 1.0, 13.0, 4.0, 0.2)
        rad = st.number_input("RAD (Chỉ số khả năng tiếp cận đường cao tốc):", 1, 24, 4, 1)
        tax = st.number_input("TAX (Tỷ lệ thuế tài sản trên $10,000):", 180.0, 720.0, 300.0, 10.0)
        ptratio = st.number_input("PTRATIO (Tỷ lệ học sinh trên giáo viên):", 12.0, 23.0, 18.0, 0.5)
        b = st.number_input("B (Chỉ số tỷ lệ người da màu):", 0.0, 400.0, 390.0, 10.0)
        lstat = st.number_input("LSTAT (% Dân số thu nhập thấp):", 1.0, 40.0, 12.0, 0.5)

    if st.button("Dự đoán giá nhà", type="primary"):
        # Tính các đặc trưng bổ sung nếu có feature engineering
        rm2 = rm ** 2
        lstat2 = lstat ** 2
        rm_lstat = rm * lstat
        log_dis = np.log1p(dis)
        log_crim = np.log1p(crim)

        raw_vec = {
            "CRIM": crim, "ZN": zn, "INDUS": indus, "CHAS": chas, "NOX": nox,
            "RM": rm, "AGE": age, "DIS": dis, "RAD": rad, "TAX": tax,
            "PTRATIO": ptratio, "B": b, "LSTAT": lstat,
            "RM2": rm2, "LSTAT2": lstat2, "RM_X_LSTAT": rm_lstat,
            "LOG_DIS": log_dis, "LOG_CRIM": log_crim
        }

        # Khớp với số lượng cột của dữ liệu train
        if train_df is not None:
            target_col = "MEDV" if "MEDV" in train_df.columns else train_df.columns[-1]
            cols = [c for c in train_df.columns if c != target_col]
            vec = np.array([[raw_vec.get(c.upper(), 0.0) for c in cols]])
        else:
            vec = np.array([[crim, zn, indus, chas, nox, rm, age, dis, rad, tax, ptratio, b, lstat]])

        # Tải scaler nếu có
        scaler_path = SAVE_DIR / "scaler.npz"
        if scaler_path.exists():
            s_data = np.load(scaler_path)
            mean = s_data["mean"]
            std = s_data["std"] if "std" in s_data else s_data["scale"]
            if vec.shape[1] == mean.shape[0]:
                vec = (vec - mean) / std

        st.markdown("### Kết quả dự đoán giá nhà:")
        cols_pred = st.columns(len(models))
        for idx, (name, model) in enumerate(models.items()):
            val = float(model.predict(vec)[0])
            with cols_pred[idx]:
                st.metric(label=name, value=f"${val:,.2f}k")


def main():
    st.set_page_config(page_title="Dự đoán Giá Nhà Boston — MLP Lab 4", page_icon="🏡", layout="wide")
    st.title("🏡 Demo Dự Đoán Giá Nhà Boston (Boston Housing Price Prediction)")
    st.write("Triển khai so sánh: Multi-Layer Perceptron (NumPy thuần) · Linear Regression · Decision Tree · Random Forest")

    models = load_models()
    test_df, train_df = load_data()

    if not models:
        st.error("Chưa tìm thấy mô hình trong models/save_model/. Hãy chạy: python models/scripts/train_model.py")
        return

    tab1, tab2 = st.tabs(["📊 Thử nghiệm trên tập Test", "🔍 Nhập thông số dự đoán"])
    with tab1:
        render_test_tab(models, test_df)
    with tab2:
        render_custom_tab(models, train_df)


if __name__ == "__main__":
    main()
