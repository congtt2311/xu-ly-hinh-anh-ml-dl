# Tạo thư mục AI prompting log

- **Ngày:** 2026-12-04
- **Người thực hiện:** <tên thành viên>
- **Công cụ AI:** Claude Code (Claude Opus 5.5) trong VS Code
- **Hạng mục:** Tài liệu
- **Loại log:** Nguyên văn

## 1. Mục tiêu

Tạo nơi lưu trữ thống nhất cho nhật ký sử dụng AI trong đồ án, phục vụ minh bạch và tái lập.

## 2. Prompt

```text
tạo thư mục viết về AI promting log
```

## 3. Phản hồi của AI (tóm tắt)

- Đề xuất đặt thư mục trong `docs/` cùng các tài liệu khác của dự án.
- Tạo `README.md` (mục đích, quy tắc, mục lục), `TEMPLATE.md` (mẫu một mục log) và thư mục `logs/`.

## 4. Kết quả áp dụng

- File thay đổi: `docs/ai-prompting-log/README.md`, `docs/ai-prompting-log/TEMPLATE.md`, `docs/ai-prompting-log/logs/2026-12-04_tao-thu-muc-prompting-log.md`
- Commit: <chưa commit>
- Giữ nguyên cấu trúc đề xuất.

## 5. Kiểm chứng

- [ ] Đã chạy `python -m pytest -q` (không cần: chỉ thay đổi tài liệu)
- [x] Đã đọc lại nội dung các file

## 6. Nhận xét

Các phiên dùng AI trước đây (NAFNet, Random Forest, báo cáo) chưa được ghi lại; nên bổ sung các mục log tương ứng nếu còn lưu lịch sử hội thoại.
