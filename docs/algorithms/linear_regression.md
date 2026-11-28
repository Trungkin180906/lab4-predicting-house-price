# THUẬT TOÁN HỒI QUY TUYẾN TÍNH (LINEAR REGRESSION)

## 1. Giới thiệu
Hồi quy tuyến tính là phương pháp thống kê cơ bản mô hình hoá mối quan hệ giữa biến phụ thuộc liên tục $y$ và một hoặc nhiều biến độc lập $X$.

Mô hình dạng:
$$y = \theta_0 + \theta_1 x_1 + \theta_2 x_2 + \dots + \theta_p x_p + \epsilon = X_b \theta$$

Trong đó:
- $X_b = [1 \mid X]$ là ma trận đặc trưng được bổ sung cột hằng số 1 cho bias.
- $\theta = [\theta_0, \theta_1, \dots, \theta_p]^T$ là vector trọng số tham số.

## 2. Phương pháp giải quyết
Trong dự án này, thuật toán được tự cài đặt bằng NumPy thuần với 2 phương pháp:

### 2.1. Phương trình chuẩn (Normal Equation)
Nghiệm giải tích tìm điểm cực tiểu của hàm mất mát MSE:
$$\theta = (X_b^T X_b)^{-1} X_b^T y$$

Được cài đặt bằng hàm ma trận giả nghịch đảo `np.linalg.pinv` để đảm bảo ổn định số học ngay cả khi ma trận suy biến.

### 2.2. Gradient Descent
Cập nhật tham số theo hướng ngược hướng gradient của hàm MSE:
$$\theta := \theta - \alpha \frac{2}{m} X_b^T (X_b \theta - y)$$

## 3. Ưu nhược điểm
- **Ưu điểm**: Dễ diễn giải, tốc độ tính toán nhanh, nghiệm giải tích chính xác khi kích thước dữ liệu vừa phải.
- **Nhược điểm**: Chỉ nắm bắt được mối quan hệ tuyến tính, nhạy cảm với ngoại lai và hiện tượng đa cộng tuyến.
