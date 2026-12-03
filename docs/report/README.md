# Báo cáo HTML

Sinh lại các trang báo cáo từ thư mục gốc:

```powershell
python generate_report.py
```

Báo cáo đọc kết quả từ `results/gopro_test_metrics_summary.csv`. PSNR/SSIM được trình bày cho NAFNet; accuracy/Macro-F1 được trình bày cho Random Forest. Bộ phân loại dự đoán mức độ mờ, không khôi phục ảnh.

Trang đánh giá nhúng tối đa ba cặp ảnh blur/sharp từ split test GoPro làm ảnh tham chiếu; đó không phải dự đoán của NAFNet. Nếu thiếu manifest hoặc ảnh gốc, báo cáo sẽ hiển thị thông báo thay vì gallery.

Dữ liệu của các thí nghiệm cũ đã được chuyển vào `archive/` để tránh nhầm lẫn với kết quả hiện tại trong `results/`.
