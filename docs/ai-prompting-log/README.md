# AI Prompting Log

Thư mục này ghi lại các lần dùng công cụ AI (Claude, ChatGPT, Copilot, ...) trong quá trình thực hiện đồ án. Mục đích:

- **Minh bạch:** nêu rõ phần nào có hỗ trợ của AI, phần nào do nhóm tự làm.
- **Tái lập:** lưu lại prompt để có thể lặp lại hoặc cải thiện về sau.
- **Đánh giá:** ghi nhận kết quả AI đưa ra đã được kiểm chứng, chỉnh sửa hay loại bỏ ra sao.

## Cấu trúc

```text
docs/ai-prompting-log/
├── README.md              # Hướng dẫn (file này)
├── TEMPLATE.md            # Mẫu cho một mục log
└── logs/
    └── YYYY-MM-DD_<chu-de>.md
```

Mỗi phiên làm việc với AI là một file trong `logs/`, đặt tên theo ngày và chủ đề ngắn, ví dụ `2026-12-04_nafnet-training.md`.

## Quy tắc ghi log

1. Sao chép `TEMPLATE.md` vào `logs/` và đổi tên theo quy ước trên.
2. Ghi **nguyên văn** prompt chính; prompt dài có thể rút gọn nhưng phải giữ ý.
3. Tóm tắt phản hồi của AI, không cần dán toàn bộ.
4. Ghi rõ **file/commit bị ảnh hưởng** để đối chiếu với lịch sử Git.
5. Luôn có phần **kiểm chứng**: đã chạy test, so sánh số liệu hay đọc lại mã chưa.
6. Không ghi mật khẩu, token, API key hay thông tin cá nhân vào log.

## Loại log

- **Nguyên văn:** ghi ngay trong lúc làm, prompt chép đúng như đã gửi.
- **Tái dựng:** viết lại sau, dựa trên lịch sử Git (các commit có dòng `Co-authored-by: Copilot`). Prompt chỉ là diễn đạt lại ý chính, không phải nguyên văn.

Từ 2026-12-04 trở đi, nhóm ghi log nguyên văn.

## Mục lục

| Ngày | Chủ đề | Công cụ | Loại | Commit | File log |
|---|---|---|---|---|---|
| 2026-11-07 | EDA và chuẩn bị dữ liệu super-resolution | GitHub Copilot | Tái dựng | `d9170f1`, `010f94a` | [link](logs/2026-11-07_eda-du-lieu-super-resolution.md) |
| 2026-11-08 | Chuyển sang khử mờ GoPro, so sánh mô hình | GitHub Copilot | Tái dựng | `fa92c37` | [link](logs/2026-11-08_chuyen-sang-gopro-deblurring.md) |
| 2026-11-09 | Dọn dẹp, đưa NAFNet vào `models/algorithms` | GitHub Copilot | Tái dựng | `e983760`, `9b61c74` | [link](logs/2026-11-09_don-dep-va-to-chuc-nafnet.md) |
| 2026-11-10 | Sửa pipeline, NAFNet làm mô hình chính, báo cáo HTML | GitHub Copilot | Tái dựng | `7413740`, `87d6cdf`, `ec29462` | [link](logs/2026-11-10_sua-pipeline-va-bao-cao-html.md) |
| 2026-11-11 | README, thiết kế dự án, thí nghiệm Wiener | GitHub Copilot | Tái dựng | `cbd2105`, `9fd6fe3`, `2bab332` | [link](logs/2026-11-11_tai-lieu-thiet-ke-du-an.md) |
| 2026-11-11 | Sửa miền giá trị đầu vào khi đánh giá | GitHub Copilot | Tái dựng | `dff039b` | [link](logs/2026-11-11_sua-mien-gia-tri-danh-gia.md) |
| 2026-12-03 | Tái cấu trúc quanh NAFNet và Random Forest | GitHub Copilot | Tái dựng | `c1cbb2d` | [link](logs/2026-12-03_tai-cau-truc-nafnet-random-forest.md) |
| 2026-12-04 | Cải thiện pipeline NAFNet và Random Forest | GitHub Copilot | Tái dựng | `159deb3` | [link](logs/2026-12-04_cai-thien-pipeline.md) |
| 2026-12-04 | Tạo thư mục AI prompting log | Claude Code | Nguyên văn | — | [link](logs/2026-12-04_tao-thu-muc-prompting-log.md) |
| 2026-12-04 | Viết và chạy EDA cho GoPro | Claude Code | Nguyên văn | — | [link](logs/2026-12-04_eda-gopro.md) |
| 2026-12-07 | Lưu lịch sử huấn luyện, dừng sớm, học tiếp từ checkpoint | Claude | Nguyên văn | — | [link](logs/2026-12-07_lich-su-huan-luyen-va-dung-som.md) |
