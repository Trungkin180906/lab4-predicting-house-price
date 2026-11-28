# THUẬT TOÁN RỪNG NGẪU NHIÊN HỒI QUY (RANDOM FOREST REGRESSOR)

## 1. Nguyên lý hoạt động
Random Forest là phương pháp học tập kết hợp (Ensemble Learning) hoạt động dựa trên kỹ thuật Bagging (Bootstrap Aggregating) kết hợp ngẫu nhiên hoá đặc trưng (Random Subspace):
1. **Lấy mẫu có hoàn lại (Bootstrap Sampling)**: Xây dựng $B$ tập dữ liệu con độc lập kích thước $N$ từ tập huấn luyện gốc.
2. **Ngẫu nhiên hoá đặc trưng**: Tại mỗi điểm chia nút của mỗi cây, chỉ chọn ngẫu nhiên một tập con các đặc trưng (thường là $\sqrt{p}$ hoặc $p/3$) để tìm điểm chia tối ưu.
3. **Trung bình hoá (Aggregation)**: Kết quả dự đoán cuối cùng là trung bình cộng dự đoán của toàn bộ $B$ cây:
   $$\hat{y}_{RF}(x) = \frac{1}{B} \sum_{b=1}^B T_b(x)$$

## 2. Ưu điểm nổi bật
- Giảm thiểu phương sai rất lớn so với cây đơn lẻ, triệt tiêu nguy cơ quá khớp.
- Cung cấp độ đo tầm quan trọng đặc trưng (Feature Importance) tự nhiên và chính xác.
- Chạy song song hiệu quả cao trên nhiều nhân CPU (`n_jobs = -1`).
