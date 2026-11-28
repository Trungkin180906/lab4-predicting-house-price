# THUẬT TOÁN CÂY QUYẾT ĐỊNH HỒI QUY (DECISION TREE REGRESSOR)

## 1. Nguyên lý hoạt động
Cây quyết định hồi quy phân vùng không gian đặc trưng nhiều chiều thành các siêu hình hộp chữ nhật không chồng lấn $R_1, R_2, \dots, R_J$. Giá trị dự đoán cho mỗi mẫu dữ liệu rơi vào vùng $R_j$ là trung bình cộng của các nhãn thực tế thuộc vùng đó:
$$\hat{y}_{R_j} = \frac{1}{|R_j|} \sum_{i \in R_j} y_i$$

## 2. Tiêu chuẩn phân chia
Tại mỗi nút cha, thuật toán duyệt qua các đặc trưng $j$ và điểm chia $s$ sao cho hàm mục tiêu giảm phương sai (MSE reduction) đạt cực đại:
$$\arg\min_{j, s} \left[ \sum_{i \in R_1(j, s)} (y_i - \hat{y}_{R_1})^2 + \sum_{i \in R_2(j, s)} (y_i - \hat{y}_{R_2})^2 \right]$$

## 3. Cấu hình kiểm soát quá khớp trong dự án
- `max_depth = 5`: Khống chế độ sâu cây để cây không học thuộc lòng dữ liệu nhiễu.
- `min_samples_split = 5`: Cần ít nhất 5 mẫu mới tiếp tục rẽ nhánh.
- `min_samples_leaf = 3`: Mỗi nút lá phải chứa tối thiểu 3 mẫu thực tế.
