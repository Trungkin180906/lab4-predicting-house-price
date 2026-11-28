# MẠNG NƠ-RON NHIỀU LỚP (MULTI-LAYER PERCEPTRON - MLP)

## 1. Giới thiệu
Multi-Layer Perceptron (MLP) là một mạng nơ-ron truyền thẳng (feedforward neural network) bao gồm:
- Lớp đầu vào (Input Layer): nhận các đặc trưng đã chuẩn hoá.
- Các lớp ẩn (Hidden Layers): áp dụng biến đổi affine và hàm phi tuyến để học các biểu diễn đặc trưng phức tạp.
- Lớp đầu ra (Output Layer): lớp tuyến tính dự đoán biến liên tục $y$.

## 2. Kiến trúc mạng trong dự án
- **Kiến trúc**: Input (13 hoặc 18 features) → Dense(32, ReLU) → Dense(16, ReLU) → Dense(1, Linear).
- **Khởi tạo trọng số**: He Initialization $W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{in}}}\right)$ tối ưu cho hàm kích hoạt ReLU.
- **Hàm kích hoạt**:
  $$\text{ReLU}(z) = \max(0, z), \quad \text{ReLU}'(z) = \mathbb{I}(z > 0)$$

## 3. Lan truyền ngược & Tối ưu hóa Adam (NumPy thuần)
- **Lan truyền ngược (Backpropagation)**: Tính toán gradient của hàm mất mát Mean Squared Error (MSE) đối với trọng số và độ lệch thông qua quy tắc chuỗi:
  $$\frac{\partial \mathcal{L}}{\partial Z} = \frac{\partial \mathcal{L}}{\partial A} \odot f'(Z)$$
  $$\frac{\partial \mathcal{L}}{\partial W} = \frac{1}{m} A_{in}^T \frac{\partial \mathcal{L}}{\partial Z}, \quad \frac{\partial \mathcal{L}}{\partial b} = \frac{1}{m} \sum \frac{\partial \mathcal{L}}{\partial Z}$$
- **Bộ tối ưu Adam (Adaptive Moment Estimation)**:
  - Moment bậc 1 (định hướng): $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$
  - Moment bậc 2 (thích nghi learning rate): $v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$
  - Hiệu chỉnh sai lệch: $\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$
  - Cập nhật tham số: $\theta_t = \theta_{t-1} - \alpha \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$
