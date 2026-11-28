# BÁO CÁO THIẾT KẾ BÀI LAB 4: DỰ ĐOÁN GIÁ NHÀ BOSTON (BOSTON HOUSING PRICE PREDICTION)

## 1. TỔNG QUAN BÀI TOÁN
- **Mục tiêu**: Xây dựng mô hình học sâu/học máy mạng nơ-ron nhiều lớp (Multi-Layer Perceptron - MLP) tự triển khai bằng NumPy thuần kết hợp thuật toán tối ưu Adam để dự đoán giá trị trung bình của nhà ở tại các khu vực ngoại ô Boston (`MEDV`).
- **Ý nghĩa thực tiễn**: Giúp các nhà đầu tư bất động sản, cơ quan quy hoạch đô thị và người mua định giá hợp lý tài sản dựa trên các đặc trưng nhân khẩu học, kinh tế và môi trường.
- **Biến mục tiêu (Target)**: `MEDV` (Median value of owner-occupied homes in $1000's - Số thực liên tục).

---

## 2. KIẾN TRÚC TOÀN BỘ HỆ THỐNG (END-TO-END PIPELINE)

```text
Dữ liệu thô (BostonHousing_raw.csv từ OpenML)
       │
       ▼
[1] Feature Engineering (feature_enginering.py)
   ├── Tạo đặc trưng bậc 2: RM^2, LSTAT^2
   ├── Tạo đặc trưng tương tác: RM * LSTAT
   └── Biến đổi logarit giảm lệch: log(DIS), log(CRIM)
       │
       ▼
[2] Data Preprocessing (data_preprocessing.py)
   ├── Chuẩn hoá tên cột và kiểm tra tính toàn vẹn dữ liệu
   ├── Xử lý giá trị khuyết thiếu (nếu có bằng trung vị median)
   ├── Phân chia tập dữ liệu: Train (70%) - Validation (15%) - Test (15%)
   └── Co giãn đặc trưng số: StandardScalerNumPy (Fit độc quyền trên Train)
       │
       ▼
[3] Model Training (train_model.py)
   ├── Multi-Layer Perceptron (MLPRegressor) tự viết thuần NumPy + Adam Optimizer
   ├── Linear Regression (Normal Equation & Gradient Descent) thuần NumPy
   ├── Decision Tree Regressor (scikit-learn wrapper)
   └── Random Forest Regressor (scikit-learn wrapper)
       │
       ▼
[4] Model Evaluation & Comparison (evaluate.py)
   ├── Đo lường sai số: MSE, RMSE, MAE, MAPE, R²
   ├── Xuất file so sánh: results/metrics.csv, results/comparison.csv
   └── Xuất biểu đồ trực quan hóa vào results/figures/ (Heatmap, Comparison, Feature Importance, Residuals...)
       │
       ▼
[5] Live Demo Application
   ├── CLI Demo nhanh: demo/predict_demo.py
   └── Web App Streamlit trực quan: demo/app.py
```
