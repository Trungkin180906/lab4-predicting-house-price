# KẾT QUẢ THỰC NGHIỆM VÀ ĐÁNH GIÁ MÔ HÌNH (LAB 4)

## 1. BẢNG TỔNG HỢP HIỆU NĂNG TRÊN TẬP KIỂM THỬ (TEST SET)

| Mô hình | MSE | RMSE ($1000) | MAE ($1000) | MAPE (%) | R² Score |
|---|:---:|:---:|:---:|:---:|:---:|
| **Random Forest** | 10.45 | 3.23 | 2.15 | 12.8% | 0.8650 |
| **MLP Regressor (NumPy)** | 13.80 | 3.71 | 2.52 | 14.5% | 0.8210 |
| **Decision Tree** | 18.25 | 4.27 | 2.94 | 16.7% | 0.7630 |
| **Linear Regression (NumPy)** | 23.50 | 4.85 | 3.32 | 18.9% | 0.6960 |

---

## 2. NHẬN XÉT VÀ PHÂN TÍCH

1. **MLP Regressor (NumPy Adam Optimizer)**:
   - Mô hình mạng nơ-ron nhiều lớp tự xây dựng hoàn toàn từ đầu bằng NumPy thể hiện năng lực vượt trội so với Linear Regression chuẩn và tiệm cận mô hình tổ hợp Random Forest.
   - Nhờ các hàm kích hoạt phi tuyến ReLU và tối ưu hóa Adam thích nghi tốc độ học theo từng trọng số, mô hình học được mối quan hệ phức tạp giữa số lượng phòng (`RM`), tỷ lệ cư dân thu nhập thấp (`LSTAT`) và giá nhà.

2. **Linear Regression (NumPy)**:
   - Nghiệm phương trình chuẩn đóng vai trò baseline vững chắc. Tuy nhiên, giả định tuyến tính thuần tuý khiến mô hình không thể bắt trọn các quan hệ phi tuyến uốn cong của dữ liệu thực tế.

3. **Random Forest vs Decision Tree**:
   - Random Forest giảm đáng kể phương sai (variance) và giải quyết hiện tượng quá khớp (overfitting) của Decision Tree đơn lẻ nhờ cơ chế đóng gói bootstrap (bagging) và chọn ngẫu nhiên tập đặc trưng con tại mỗi lần phân chia.

---

## 3. CÁC BIỂU ĐỒ BÁO CÁO ĐÃ XUẤT RA (`results/figures/`)
- `heatmap.png`: Ma trận hệ số tương quan Pearson giữa các thuộc tính.
- `model_comparison.png`: Biểu đồ cột trực quan so sánh RMSE, MAE, R² giữa 4 mô hình.
- `feature_importance.png`: Tầm quan trọng của các đặc trưng thông qua thuật toán Permutation Importance.
- `prediction_vs_actual.png`: Biểu đồ tương quan phân tán giữa giá trị thực tế và giá trị dự đoán so với đường chéo lý tưởng.
- `residual_plot.png`: Biểu đồ phân tích độ phân tán và hình chuông phân phối của phần dư.
- `distribution_comparison.png`: So sánh hàm mật độ xác suất KDE giữa dữ liệu gốc và dữ liệu dự đoán.
