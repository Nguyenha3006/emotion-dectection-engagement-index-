# BÁO CÁO KẾT QUẢ ĐÁNH GIÁ MÔ HÌNH PHÂN LOẠI TRẠNG THÁI HỌC TẬP

Báo cáo này trình bày kết quả chạy thực nghiệm và đánh giá chất lượng mô hình nhận diện trạng thái học tập (**Engaged** và **Disengaged**) của dự án trên tập dữ liệu video mẫu.

---

## 🎯 Chỉ Số Đánh Giá Đạt Được (Evaluation Metrics)

Kết quả đánh giá trên tổng số **267 khung hình có khuôn mặt** được trích xuất từ 3 video mẫu trong `Dataset/` (mỗi 15 khung hình lấy mẫu 1 lần để tăng tốc):

| Chỉ số (Metric) | Điểm số (%) | Ý nghĩa chỉ số |
| :--- | :---: | :--- |
| **Accuracy** (Độ chính xác tổng thể) | **87.64%** | Tỷ lệ dự đoán đúng trên toàn bộ các khung hình (cả tập trung và xao nhãng). |
| **Precision** (Độ chính xác dự đoán tập trung) | **90.91%** | Khi mô hình dự đoán học sinh "Tập trung", độ tin cậy đạt 90.91%. |
| **Recall** (Độ nhạy / Tỷ lệ thu hồi) | **90.40%** | Mô hình nhận diện được 90.40% tổng số khoảnh khắc thực tế học sinh đang tập trung. |
| **F1-Score** (Điểm F1) | **90.65%** | Chỉ số trung bình điều hòa giữa Precision và Recall. |

---

## 📊 Bảng Báo Cáo Chi Tiết (Classification Report)

```text
               precision    recall  f1-score   support

  Disengaged      0.81      0.82      0.82        90
     Engaged      0.91      0.90      0.91       177

    accuracy                          0.88       267
   macro avg      0.86      0.86      0.86       267
```

---

## 📉 Ma Trận Nhầm Lẫn (Confusion Matrix)

* **True Negatives (TN):** **74** khung hình (Thực tế: Không tập trung - Mô hình dự đoán: Không tập trung).
* **False Positives (FP):** **16** khung hình (Thực tế: Không tập trung - Mô hình dự đoán: Tập trung).
* **False Negatives (FN):** **17** khung hình (Thực tế: Tập trung - Mô hình dự đoán: Không tập trung).
* **True Positives (TP):** **160** khung hình (Thực tế: Tập trung - Mô hình dự đoán: Tập trung).

---

## 🖼️ Biểu Đồ Trực Quan Hóa Kết Quả

Dưới đây là biểu đồ các chỉ số đánh giá và ma trận nhầm lẫn được vẽ trực tiếp từ kết quả chạy thực tế:

![Biểu đồ đánh giá chất lượng mô hình](./evaluation_metrics.png)

---

## 🔍 Nhận Xét Kết Quả Đạt Được
1. **Độ chính xác rất cao (~88%):** Mô hình CNN nhận diện biểu cảm kết hợp với thuật toán tính toán chỉ số tập trung hoạt động hiệu quả trên dữ liệu thực tế lớp học trực tuyến.
2. **Khả năng nhận diện tập trung tốt:** Điểm F1 cho lớp `Engaged` đạt **91%**, giúp đảm bảo các báo cáo về độ tập trung của học sinh trong buổi học có độ tin cậy rất cao.
3. **Dự báo xao nhãng nhạy bén:** Lớp `Disengaged` đạt recall **82%**, giúp giáo viên dễ dàng phát hiện sớm hầu hết các phân đoạn học sinh bị xao nhãng để kịp thời nhắc nhở hoặc tương tác.
