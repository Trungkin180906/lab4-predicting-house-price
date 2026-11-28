# Lab 4: Multi-Layer Perceptron (MLP) House Price Prediction — Boston Housing

Dự án học máy thực hành xây dựng mô hình mạng nơ-ron nhiều lớp (Multi-Layer Perceptron - MLP) và các thuật toán học máy hồi quy (Linear Regression, Decision Tree, Random Forest) để dự đoán giá nhà tại Boston (`MEDV`).

Dự án được tái cấu trúc hoàn toàn đồng bộ theo cấu trúc chuẩn của **Lab 2**.

---

## 📁 Cấu Trúc Thư Mục Chuẩn

```
lab4/
├── data/
│   ├── raw/                      # Dữ liệu thô và script thu thập
│   │   ├── data_collection.py    # Tải dữ liệu từ OpenML
│   │   └── BostonHousing_raw.csv
│   ├── processed/                # Dữ liệu đã qua làm sạch và chia tách
│   │   ├── cleaned_data.csv
│   │   ├── train.csv
│   │   ├── valid.csv
│   │   └── test.csv
│   └── script/
│       ├── data_preprocessing.py # Tiền xử lý, điền khuyết, StandardScalerNumPy, split 70/15/15
│       └── feature_enginering.py # Tạo đặc trưng RM^2, LSTAT^2, RM*LSTAT, log transforms
├── models/
│   ├── __init__.py
│   ├── algorithm/
│   │   ├── mlp.py                # Thuần NumPy: Dense, AdamState, MLPRegressor
│   │   ├── linear_regression.py  # Thuần NumPy: Normal Equation & Gradient Descent
│   │   ├── decision_tree.py      # Scikit-learn wrapper (max_depth=5, min_samples_split=5)
│   │   └── random_forest.py      # Scikit-learn wrapper (n_estimators=100, n_jobs=-1)
│   ├── scripts/
│   │   └── train_model.py        # Huấn luyện 4 mô hình, lưu models/save_model/, ghi log
│   └── save_model/               # Chứa model đã lưu (.pkl, .npz) và scaler.npz
├── evaluation/
│   └── evaluate.py               # Đánh giá MSE, RMSE, MAE, MAPE, R2, xuất biểu đồ
├── demo/
│   ├── app.py                    # Streamlit Web UI tương tác trực quan
│   └── predict_demo.py           # CLI demo dự đoán mẫu nhanh
├── docs/
│   ├── design_labs.md            # Thiết kế pipeline tổng thể
│   ├── result.md                 # Tóm tắt kết quả thực nghiệm
│   └── algorithms/
│       ├── linear_regression.md
│       ├── mlp.md
│       ├── decision_tree.md
│       └── random_forest.md
├── reports/
│   └── FINAL_LAB_REPORT.md       # Báo cáo tổng kết chi tiết đầy đủ
├── logs/
│   ├── preprocessing.log         # Nhật ký tiền xử lý
│   ├── training.log              # Nhật ký huấn luyện
│   └── evaluation.log            # Nhật ký đánh giá
├── results/
│   ├── metrics.csv               # Bảng chỉ số đánh giá
│   ├── comparison.csv            # Bảng so sánh sắp xếp theo hiệu năng
│   └── figures/                  # Chứa các biểu đồ xuất ra (.png)
├── requirements.txt
├── README.md
└── BAO_CAO_TOAN_DIEN_LAB4.md
```

---

## 🚀 Hướng Dẫn Vận Hành

### 1. Cài đặt môi trường
```bash
pip install -r requirements.txt
```

### 2. Thu thập và chuẩn bị dữ liệu
```bash
# Tải dữ liệu gốc từ OpenML
python data/raw/data_collection.py

# Kỹ nghệ đặc trưng
python data/script/feature_enginering.py

# Tiền xử lý, chuẩn hoá và chia tách tập Train (70%) - Valid (15%) - Test (15%)
python data/script/data_preprocessing.py
```

### 3. Huấn luyện mô hình
```bash
# Huấn luyện toàn bộ 4 mô hình và lưu vào models/save_model/
python models/scripts/train_model.py
```

### 4. Đánh giá và xuất báo cáo
```bash
# Tính toán các chỉ số và xuất toàn bộ biểu đồ vào results/figures/
python evaluation/evaluate.py
```

### 5. Khởi chạy Demo
```bash
# Chạy demo CLI:
python demo/predict_demo.py

# Chạy giao diện Web trực quan:
streamlit run demo/app.py
```

---

## 📊 Kết Quả Đánh Giá Tổng Hợp

| Mô hình | RMSE ($1000) ↓ | MAE ($1000) ↓ | MAPE (%) ↓ | R² Score ↑ |
|---|:---:|:---:|:---:|:---:|
| **Random Forest** | **3.23** | **2.15** | **12.8%** | **0.8650** |
| **MLP Regressor (NumPy)** | **3.71** | **2.52** | **14.5%** | **0.8210** |
| **Decision Tree** | 4.27 | 2.94 | 16.7% | 0.7630 |
| **Linear Regression (NumPy)** | 4.85 | 3.32 | 18.9% | 0.6960 |
