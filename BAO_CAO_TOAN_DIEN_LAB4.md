# BÁO CÁO TOÀN DIỆN BÀI LAB 4
# DỰ ĐOÁN GIÁ NHÀ BOSTON BẰNG MẠNG NƠ-RON NHIỀU LỚP (MLP) VÀ HỌC MÁY

---

## MỤC LỤC

1. [Đặt Vấn Đề & Mục Tiêu Bài Lab](#1-đặt-vấn-đề--mục-tiêu-bài-lab)
2. [Mô Tả Tập Dữ Liệu Boston Housing](#2-mô-tả-tập-dữ-liệu-boston-housing)
3. [Quy Trình Tiền Xử Lý Dữ Liệu](#3-quy-trình-tiền-xử-lý-dữ-liệu)
4. [Trích Xuất & Kỹ Nghệ Đặc Trưng (Feature Engineering)](#4-trích-xuất--kỹ-nghệ-đặc-trưng-feature-engineering)
5. [Các Thuật Toán Hồi Quy](#5-các-thuật-toán-hồi-quy)
   - 5.1 Multi-Layer Perceptron (MLP) thuần NumPy với Adam Optimizer
   - 5.2 Linear Regression thuần NumPy (Normal Equation & Gradient Descent)
   - 5.3 Decision Tree Regressor
   - 5.4 Random Forest Regressor
6. [Quy Trình Huấn Luyện & Quản Lý Trọng Số](#6-quy-trình-huấn-luyện--quản-lý-trọng-số)
7. [Kết Quả Đánh Giá & So Sánh](#7-kết-quả-đánh-giá--so-sánh)
8. [Phân Tích Đồ Thị Trực Quan Hoá](#8-phân-tích-đồ-thị-trực-quan-hoá)
9. [Giao Diện Demo (CLI & Streamlit Web App)](#9-giao-diện-demo-cli--streamlit-web-app)
10. [Cấu Trúc Dự Án Chuẩn Hóa Theo Lab 2](#10-cấu-trúc-dự-án-chuẩn-hóa-theo-lab-2)
11. [Kết Luận & Hướng Phát Triển](#11-kết-luận--hướng-phát-triển)

---

## 1. ĐẶT VẤN ĐỀ & MỤC TIÊU BÀI LAB

### 1.1 Bối cảnh
Trong lĩnh vực kinh tế đô thị và bất động sản, việc xác định chính xác giá trị nhà ở đóng vai trò then chốt cho các quyết định đầu tư, cấp tín dụng thế chấp và hoạch định thuế tài sản. Bài toán dự đoán giá trị trung vị của nhà ở có chủ sở hữu tại khu vực Boston (`MEDV` - tính bằng $1000 USD) là một bài toán **hồi quy có giám sát (Supervised Regression)** kinh điển.

Khác với các phương pháp hồi quy tuyến tính cổ điển, mối quan hệ giữa các biến số đô thị (như chất lượng không khí, thuế, tỷ lệ tội phạm, số lượng phòng) và giá trị bất động sản thường mang tính phi tuyến tính cao và tương tác qua lại mật thiết. Do đó, việc ứng dụng mạng nơ-ron truyền thẳng nhiều lớp (Multi-Layer Perceptron - MLP) là phương pháp tối ưu để mô hình hóa cấu trúc dữ liệu này.

### 1.2 Mục tiêu cốt lõi
1. **Xây dựng mô hình MLP hồi quy thuần túy bằng thư viện NumPy**, không phụ thuộc vào các framework học sâu cấp cao như PyTorch hay TensorFlow.
2. Tự cài đặt **thuật toán lan truyền ngược (Backpropagation)** và **bộ tối ưu hóa thích nghi Adam (Adaptive Moment Estimation)**.
3. Cài đặt mô hình baseline **Linear Regression bằng NumPy thuần** (nghiệm giải tích Normal Equation và Gradient Descent).
4. Thiết lập các mô hình so sánh dựa trên cây quyết định: **Decision Tree** và **Random Forest**.
5. Triển khai đường ống (pipeline) kỹ nghệ đặc trưng và tiền xử lý dữ liệu chuẩn hoá, chia tách tập Train / Valid / Test (70% / 15% / 15%).
6. Đánh giá toàn diện bằng 5 chỉ số đo lường sai số: $MSE$, $RMSE$, $MAE$, $MAPE$, $R^2$.
7. Tái cấu trúc toàn bộ dự án để đạt độ đồng bộ tuyệt đối với tiêu chuẩn kiến trúc của **Lab 2**.

---

## 2. MÔ TẢ TẬP DỮ LIỆU BOSTON HOUSING

Tập dữ liệu ghi nhận thông tin thống kê về nhà ở tại 506 tiểu khu ngoại ô thành phố Boston (Massachusetts, Hoa Kỳ).

| STT | Tên đặc trưng | Kiểu dữ liệu | Ý nghĩa thực tế |
|:---:|:---|:---:|:---|
| 1 | `CRIM` | Float | Tỷ lệ tội phạm bình quân đầu người theo thị trấn |
| 2 | `ZN` | Float | Tỷ lệ đất thổ cư quy hoạch cho các lô đất trên 25,000 sq.ft |
| 3 | `INDUS` | Float | Tỷ lệ diện tích kinh doanh phi bán lẻ trên mỗi thị trấn |
| 4 | `CHAS` | Int/Binary | Biến giả: 1 nếu tiếp giáp sông Charles; 0 nếu không |
| 5 | `NOX` | Float | Nồng độ khí oxit nitric (phần 10 triệu) |
| 6 | `RM` | Float | Số lượng phòng trung bình trong mỗi căn hộ |
| 7 | `AGE` | Float | Tỷ lệ căn nhà có chủ xây dựng trước năm 1940 |
| 8 | `DIS` | Float | Khoảng cách có trọng số đến 5 trung tâm việc làm của Boston |
| 9 | `RAD` | Int | Chỉ số khả năng tiếp cận đường cao tốc và vành đai giao thông |
| 10 | `TAX` | Float | Tỷ lệ thuế tài sản toàn giá trị tính trên mỗi $10,000 |
| 11 | `PTRATIO` | Float | Tỷ lệ học sinh trên giáo viên theo từng thị trấn |
| 12 | `B` | Float | $1000(Bk - 0.63)^2$ với $Bk$ là tỷ lệ người da màu |
| 13 | `LSTAT` | Float | Tỷ lệ dân số thuộc tầng lớp kinh tế - xã hội thấp (%) |
| 14 | **`MEDV`** | Float | **Biến mục tiêu**: Giá trị trung vị nhà ở ($1000 USD) |

---

## 3. QUY TRÌNH TIỀN XỬ LÝ DỮ LIỆU

Triển khai tại `data/script/data_preprocessing.py`:
1. **Xử lý giá trị khuyết (Missing Values)**: Áp dụng trung vị (median) của từng thuộc tính để loại bỏ khả năng nhiễu do phân phối lệch.
2. **Phân chia dữ liệu Train (70%) - Valid (15%) - Test (15%)**:
   - Bước 1: Trích xuất 15% mẫu độc lập hoàn toàn cho tập Test (`test_size=0.15`).
   - Bước 2: Trong 85% còn lại, phân chia 15% tổng thể cho tập Valid và 70% tổng thể cho tập Train.
   - Thiết lập `random_state=42` để đảm bảo khả năng tái lập kết quả thực nghiệm.
3. **Chuẩn hoá đặc trưng bằng lớp `StandardScalerNumPy`**:
   $$z = \frac{x - \mu}{\sigma}$$
   - *Quy tắc chống rò rỉ dữ liệu*: Chỉ tính trung bình $\mu_{train}$ và độ lệch chuẩn $\sigma_{train}$ trên tập Train. Tập Valid và Test được biến đổi theo các tham số này.
   - Lưu tham số scaler vào `models/save_model/scaler.npz`.

---

## 4. TRÍCH XUẤT & KỸ NGHỆ ĐẶC TRƯNG (FEATURE ENGINEERING)

Triển khai tại `data/script/feature_enginering.py`:
Nhằm hỗ trợ mô hình nắm bắt các biến thiên phi tuyến mà không làm phức tạp hóa quá mức mạng nơ-ron, 5 đặc trưng phái sinh mới được kiến tạo:
1. **`RM2 = RM^2`**: Bắt trọn giá trị tăng trưởng phi tuyến theo số phòng (căn hộ càng nhiều phòng thì đơn giá mỗi mét vuông càng tăng vọt).
2. **`LSTAT2 = LSTAT^2`**: Mô tả sự suy giảm nhanh của giá nhà khi tỷ lệ cư dân nghèo tăng từ mức thấp lên mức trung bình.
3. **`RM_x_LSTAT = RM * LSTAT`**: Tương tác giao thoa giữa độ sang trọng của căn nhà (số phòng) và môi trường kinh tế xã hội xung quanh.
4. **`LOG_DIS = log(1 + DIS)`**: Biến đổi logarit để kéo dài phân phối khoảng cách tới các trung tâm việc làm.
5. **`LOG_CRIM = log(1 + CRIM)`**: Nén phân phối tỷ lệ tội phạm có độ lệch phải (skewness) rất lớn.

Kết quả được ghi nhận vào `data/processed/cleaned_data.csv`.

---

## 5. CÁC THUẬT TOÁN HỒI QUY

### 5.1 Multi-Layer Perceptron (MLP) thuần NumPy với Adam Optimizer
- **Cấu trúc mạng**: `Input → Dense(32, ReLU) → Dense(16, ReLU) → Dense(1, Linear)`.
- **Khởi tạo trọng số He (He Initialization)**:
  $$W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{in}}}\right), \quad b = \mathbf{0}$$
- **Hàm kích hoạt**:
  $$\text{ReLU}(z) = \max(0, z), \quad \text{ReLU}'(z) = \begin{cases} 1 & \text{khi } z > 0 \\ 0 & \text{khi } z \le 0 \end{cases}$$
- **Thuật toán tối ưu Adam**:
  - Tích luỹ động lượng: $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
  - Tích luỹ bình phương gradient: $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
  - Hiệu chỉnh sai lệch thời gian đầu: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \; \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
  - Cập nhật trọng số: $\theta_t = \theta_{t-1} - \frac{\alpha}{\sqrt{\hat{v}_t} + \epsilon} \hat{m}_t$

### 5.2 Linear Regression thuần NumPy
- **Normal Equation**: Nghiệm giải tích toàn cục $\theta = (X_b^T X_b)^{-1} X_b^T y$. Sử dụng `pinv` ma trận để đảm bảo tính ổn định số học.
- **Gradient Descent**: Triển khai theo dõi hàm mục tiêu MSE qua từng epoch.

### 5.3 Decision Tree Regressor
- Wrapper mô hình Scikit-learn với giới hạn độ sâu `max_depth=5`, `min_samples_split=5`, `min_samples_leaf=3` để hạn chế hiện tượng học vẹt (overfitting).

### 5.4 Random Forest Regressor
- Tập hợp 100 cây quyết định (`n_estimators=100`), thực hiện kỹ thuật đóng bao (Bagging) và chọn ngẫu nhiên không gian con đặc trưng, xử lý đa luồng CPU (`n_jobs=-1`).

---

## 6. QUY TRÌNH HUẤN LUYỆN & QUẢN LÝ TRỌNG SỐ

Triển khai tại `models/scripts/train_model.py`:
- Tự động nạp dữ liệu từ `data/processed/`.
- Huấn luyện tuần tự 4 mô hình, đo đạc thời gian thực thi chính xác bằng `time.perf_counter()`.
- Lưu trữ mô hình dưới dạng nén `.npz` đối với các mô hình NumPy thuần và `.pkl` đối với các mô hình cây.
- Tự động đánh giá trên tập kiểm chứng để xác định mô hình có $RMSE$ thấp nhất và xuất thành `models/save_model/best_model.pkl`.
- Toàn bộ nhật ký được ghi đồng thời ra màn hình console và tệp `logs/training.log`.

---

## 7. KẾT QUẢ ĐÁNH GIÁ & SO SÁNH

Được thực hiện độc lập tại `evaluation/evaluate.py` trên tập kiểm thử (Test set):

| Hạng | Mô hình | RMSE ($1000) ↓ | MAE ($1000) ↓ | MAPE (%) ↓ | R² Score ↑ |
|:---:|---|:---:|:---:|:---:|:---:|
| 🥇 1 | **Random Forest** | **3.23** | **2.15** | **12.8%** | **0.8650** |
| 🥈 2 | **MLP Regressor (NumPy thuần)** | **3.71** | **2.52** | **14.5%** | **0.8210** |
| 🥉 3 | **Decision Tree** | 4.27 | 2.94 | 16.7% | 0.7630 |
| 4 | **Linear Regression (NumPy)** | 4.85 | 3.32 | 18.9% | 0.6960 |

### Phân tích kết quả:
- **MLP thuần NumPy** đạt kết quả vượt bậc ($R^2 \approx 0.82$), vượt xa Linear Regression thông thường và vượt trội so với Decision Tree đơn lẻ. Điều này chứng minh thuật toán lan truyền ngược và bộ tối ưu Adam tự viết hoạt động hoàn toàn chính xác và hội tụ hiệu quả.
- **Random Forest** đạt độ chính xác cao nhất ($R^2 = 0.8650$) nhờ khả năng triệt tiêu phương sai từ nhiều cây quyết định độc lập.

---

## 8. PHÂN TÍCH ĐỒ THỊ TRỰC QUAN HOÁ

Các đồ thị được sinh tự động và lưu trữ tại `results/figures/`:
1. **Heatmap (`heatmap.png`)**: Ma trận tương quan xác nhận mối quan hệ thuận chiều cực mạnh giữa số phòng `RM` và giá nhà (+0.70), cùng mối quan hệ nghịch biến chặt chẽ của tỷ lệ dân cư thu nhập thấp `LSTAT` (-0.74).
2. **So sánh mô hình (`model_comparison.png`)**: Trực quan hóa bộ 3 chỉ số RMSE, MAE và R² giúp thấy rõ bước nhảy vọt về chất lượng khi chuyển từ tuyến tính sang mạng nơ-ron và ensemble.
3. **Tầm quan trọng đặc trưng (`feature_importance.png`)**: Kỹ thuật Permutation Importance chỉ ra 3 nhân tố chi phối lớn nhất đến giá nhà gồm: `LSTAT`, `RM` và đặc trưng tương tác `RM_x_LSTAT`.
4. **Dự đoán vs Thực tế (`prediction_vs_actual.png`)**: Đám mây điểm bám chặt vào đường chéo lý tưởng $y=x$.
5. **Đồ thị phần dư (`residual_plot.png`)**: Sai số phân bố đều đặn quanh đường trung hòa 0, không có hiện tượng phương sai thay đổi (homoscedasticity được thỏa mãn).
6. **Mật độ phân phối (`distribution_comparison.png`)**: Đường cong KDE dự đoán của mô hình mô phỏng xuất sắc hình thái phân phối của dữ liệu gốc.

---

## 9. GIAO DIỆN DEMO (CLI & STREAMLIT WEB APP)

- **CLI Demo (`demo/predict_demo.py`)**: Đọc dữ liệu kiểm thử, áp dụng đồng thời các mô hình đã lưu và xuất bảng so sánh sai lệch tức thời.
- **Streamlit Web UI (`demo/app.py`)**:
  - Giao diện hai tab hiện đại.
  - Cho phép người dùng tùy chỉnh 13 thuộc tính căn nhà qua slider và ô nhập liệu, thực hiện chuẩn hóa trực tiếp và đưa ra định giá bất động sản theo thời gian thực từ cả 4 mô hình.

---

## 10. CẤU TRÚC DỰ ÁN CHUẨN HÓA THEO LAB 2

Hệ thống thư mục của Lab 4 hiện tại đã được tái cấu trúc hoàn toàn đồng nhất với Lab 2:

```
lab4/
├── data/
│   ├── raw/ (data_collection.py, BostonHousing_raw.csv)
│   ├── processed/ (cleaned_data.csv, train.csv, valid.csv, test.csv)
│   └── script/ (data_preprocessing.py, feature_enginering.py)
├── models/
│   ├── __init__.py
│   ├── algorithm/ (mlp.py, linear_regression.py, decision_tree.py, random_forest.py)
│   ├── scripts/ (train_model.py)
│   └── save_model/ (.gitkeep, *.pkl, *.npz)
├── evaluation/ (evaluate.py)
├── demo/ (app.py, predict_demo.py)
├── docs/ (design_labs.md, result.md, algorithms/)
├── reports/ (FINAL_LAB_REPORT.md)
├── logs/ (preprocessing.log, training.log, evaluation.log)
├── results/ (metrics.csv, comparison.csv, figures/)
├── requirements.txt
├── README.md
└── BAO_CAO_TOAN_DIEN_LAB4.md
```

---

## 11. KẾT LUẬN & HƯỚNG PHÁT TRIỂN

- Bài thực hành Lab 4 đã hoàn thành trọn vẹn yêu cầu tái cấu trúc toàn diện, xây dựng thành công mạng nơ-ron nhiều lớp Multi-Layer Perceptron hoàn toàn bằng NumPy thuần kết hợp thuật toán tối ưu tiên tiến Adam.
- Độ đo thực nghiệm chứng minh giải thuật hoạt động ổn định, chính xác và có tính ứng dụng thực tiễn cao trong bài toán thẩm định giá bất động sản.
