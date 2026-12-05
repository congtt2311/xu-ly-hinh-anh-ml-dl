"""Generate a small, linked HTML report website for the deblurring project."""

from __future__ import annotations

import csv
import base64
import html
import io
import math
import sys
from datetime import date
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from config import (
    MANIFEST_PATH,
    NAFNET_CHECKPOINT_PATH,
    REPORT_PATH,
    RANDOM_FOREST_CHECKPOINT_PATH,
)


PAGES = (
    ("index.html", "Tổng quan"),
    ("01_data_report.html", "Dữ liệu"),
    ("02_feature_pipeline_report.html", "Pipeline"),
    ("03_model_training_report.html", "Huấn luyện"),
    ("04_model_evaluation_report.html", "Đánh giá"),
)

STYLES = """
:root{color-scheme:light;--ink:#172554;--muted:#64748b;--blue:#2563eb;--line:#dbe4f0;--bg:#f3f6fb;--green:#059669;--amber:#b45309}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:#1e293b;font:15px/1.65 "Segoe UI",Arial,sans-serif}
.layout{max-width:1120px;margin:26px auto;padding:0 20px}
.topbar{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-bottom:18px}
.brand{color:var(--ink);font-weight:800;text-decoration:none}
nav{display:flex;flex-wrap:wrap;gap:7px}
nav a{padding:7px 10px;border-radius:8px;color:#475569;text-decoration:none;font-size:13px}
nav a:hover,nav a.active{background:#dbeafe;color:#1d4ed8}
.hero{padding:36px;border-radius:18px;color:white;background:linear-gradient(120deg,#102a56,#2563eb)}
.eyebrow{color:#bfdbfe;font-size:11px;font-weight:800;letter-spacing:.14em}
h1{margin:8px 0;font-size:clamp(28px,4vw,40px);line-height:1.15}
.hero p{max-width:780px;margin:0;color:#dbeafe}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin-top:18px}
.pill{padding:5px 11px;border:1px solid #ffffff55;border-radius:99px;font-size:13px}
section,.panel{margin-top:18px;padding:22px;border:1px solid var(--line);border-radius:14px;background:white;box-shadow:0 8px 26px #0f172a0a}
h2{margin:0 0 12px;color:var(--ink);font-size:21px}
h3{margin:0 0 8px;color:var(--ink);font-size:17px}
p{margin:8px 0}
.muted,.caption{color:var(--muted)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
.stat,.link-card{padding:17px;border:1px solid var(--line);border-radius:12px;background:#f8fafc}
.stat strong{display:block;color:var(--ink);font-size:25px}
.stat span{color:var(--muted);font-size:13px}
.link-card{display:block;color:inherit;text-decoration:none}
.link-card:hover{border-color:#93c5fd;background:#eff6ff}
.link-card b{display:block;margin-bottom:4px;color:#1d4ed8}
.table-wrap{overflow-x:auto}
table{width:100%;border-collapse:collapse;text-align:left}
th,td{padding:11px 13px;border-bottom:1px solid var(--line);white-space:nowrap}
th{background:#f8fafc;color:#334155}
.note{margin-top:14px;padding:13px 15px;border-left:4px solid #f59e0b;background:#fffbeb}
.ok{border-left-color:var(--green);background:#ecfdf5}
.steps{display:grid;gap:10px}
.step{padding:14px 16px;border:1px solid var(--line);border-radius:11px;background:#f8fafc}
.step b{color:#1d4ed8}
code,pre{font-family:Consolas,"Courier New",monospace}
pre{overflow-x:auto;padding:14px;border-radius:10px;background:#0f172a;color:#e2e8f0}
.chart{display:block;width:100%;max-width:760px}
.chart-label{fill:#334155;font-size:14px}
.chart-value{fill:#0f172a;font-size:13px;font-weight:600}
.bar-track{fill:#e8eef8}
.bar{fill:var(--blue)}
.bar.baseline{fill:#94a3b8}
td.diag{background:#dbeafe;font-weight:700;color:var(--ink)}
.delta-up{color:var(--green);font-weight:700}
.delta-down{color:#dc2626;font-weight:700}
.sample-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.sample-pair{display:grid;grid-template-columns:1fr 1fr;gap:10px}
.sample-pair figure{margin:0;min-width:0}
.sample-pair img{display:block;width:100%;height:auto;border-radius:8px}
.sample-pair figcaption{margin-top:5px;color:var(--muted);font-size:13px}
.footer{padding:20px 4px;color:var(--muted);font-size:12px}
@media(max-width:700px){.layout{margin:14px auto;padding:0 12px}.topbar{align-items:flex-start;flex-direction:column}.hero{padding:25px 21px}section,.panel{padding:17px}}
@media print{body{background:white}.layout{margin:0 auto}section,.panel{break-inside:avoid;box-shadow:none}}
"""


def _read_results(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.is_file():
        return []
    with csv_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required_fields = {"model", "images"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(
                f"Model summary CSV must contain these columns: "
                f"{', '.join(sorted(required_fields))}"
            )

        rows = []
        for line_number, row in enumerate(reader, start=2):
            if row["model"] not in {"nafnet", "random_forest"}:
                continue
            try:
                images = int(row["images"])
                psnr = float(row["mean_psnr_db"]) if row.get("mean_psnr_db") else None
                ssim = float(row["mean_ssim"]) if row.get("mean_ssim") else None
                inference_ms = (
                    float(row["mean_inference_ms"])
                    if row.get("mean_inference_ms")
                    else None
                )
                accuracy = float(row["accuracy"]) if row.get("accuracy") else None
                macro_f1 = float(row["macro_f1"]) if row.get("macro_f1") else None
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid model summary on CSV line {line_number}"
                ) from exc
            metrics = [psnr, ssim, inference_ms, accuracy, macro_f1]
            if images <= 0 or any(
                value is not None and not math.isfinite(value) for value in metrics
            ):
                raise ValueError(f"Invalid model summary on CSV line {line_number}")
            if ssim is not None and not 0 <= ssim <= 1:
                raise ValueError(f"SSIM must be between 0 and 1 on line {line_number}")
            if accuracy is not None and not 0 <= accuracy <= 1:
                raise ValueError(f"Accuracy must be between 0 and 1 on line {line_number}")
            if macro_f1 is not None and not 0 <= macro_f1 <= 1:
                raise ValueError(f"Macro F1 must be between 0 and 1 on line {line_number}")
            rows.append(
                {
                    "model": row["model"],
                    "images": str(images),
                    "psnr": f"{psnr:.4f}" if psnr is not None else "",
                    "ssim": f"{ssim:.4f}" if ssim is not None else "",
                    "inference_ms": (
                        f"{inference_ms:,.2f}" if inference_ms is not None else ""
                    ),
                    "accuracy": f"{accuracy:.4f}" if accuracy is not None else "",
                    "macro_f1": f"{macro_f1:.4f}" if macro_f1 is not None else "",
                }
            )
    return rows


def _read_dataset_summary(manifest_path: Path) -> tuple[dict[str, int], int, str | None]:
    if not manifest_path.is_file():
        return {}, 0, f"Không tìm thấy manifest: {manifest_path}"

    counts: dict[str, int] = {}
    sequences: set[str] = set()
    with manifest_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_fields = {"split", "sequence", "blur", "sharp"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected GoPro manifest columns in {manifest_path}")
        for line_number, row in enumerate(reader, start=2):
            split = row["split"]
            if split not in {"train", "valid", "test"}:
                raise ValueError(f"Invalid dataset split on manifest line {line_number}")
            if not row["blur"] or not row["sharp"]:
                raise ValueError(f"Empty image path on manifest line {line_number}")
            counts[split] = counts.get(split, 0) + 1
            sequences.add(f"{split}:{row['sequence']}")
    return counts, len(sequences), None


def _image_data_uri(image_path: Path) -> str:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        image.thumbnail((640, 360))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=78, optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _dataset_gallery(manifest_path: Path) -> str:
    if not manifest_path.is_file():
        return (
            '<p class="note">Ảnh minh họa chưa được tạo vì không tìm thấy '
            f"manifest <code>{html.escape(str(manifest_path))}</code>. "
            "Hãy chuẩn bị dataset GoPro rồi sinh lại báo cáo.</p>"
        )

    with manifest_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required_fields = {"split", "sequence", "blur", "sharp"}
        if reader.fieldnames is None or not required_fields.issubset(reader.fieldnames):
            raise ValueError(f"Unexpected GoPro manifest columns in {manifest_path}")
        examples: list[dict[str, str]] = []
        seen_sequences: set[str] = set()
        for row in reader:
            if row["split"] != "test":
                continue
            if not row["sequence"] or not row["blur"] or not row["sharp"]:
                raise ValueError("Empty sequence or image path in GoPro test manifest")
            if row["sequence"] in seen_sequences:
                continue
            seen_sequences.add(row["sequence"])
            examples.append(row)
            if len(examples) == 3:
                break

    if not examples:
        return '<p class="note">Manifest không có cặp ảnh test để minh họa.</p>'

    cards = []
    for row in examples:
        paths = []
        for field in ("blur", "sharp"):
            relative_path = Path(row[field])
            if relative_path.is_absolute() or ".." in relative_path.parts:
                raise ValueError(f"Invalid {field} path in GoPro manifest: {row[field]}")
            image_path = (ROOT / relative_path).resolve()
            try:
                image_path.relative_to(ROOT)
            except ValueError as exc:
                raise ValueError(
                    f"{field} path escapes project root in GoPro manifest: {row[field]}"
                ) from exc
            paths.append(image_path)

        blur_path, sharp_path = paths
        if not blur_path.is_file() or not sharp_path.is_file():
            return (
                '<p class="note">Không thể nhúng ảnh minh họa: thiếu ảnh GoPro '
                f"trong cặp <code>{html.escape(row['sequence'])}/"
                f"{html.escape(Path(row['blur']).name)}</code>. "
                "Hãy khôi phục dataset rồi sinh lại báo cáo.</p>"
            )

        title = html.escape(f"{row['sequence']} · {Path(row['blur']).name}")
        cards.append(
            f'<article class="stat"><h3>{title}</h3><div class="sample-pair">'
            f'<figure><img src="{_image_data_uri(blur_path)}" '
            'alt="Ảnh blur đầu vào"><figcaption>Blur · đầu vào</figcaption></figure>'
            f'<figure><img src="{_image_data_uri(sharp_path)}" '
            'alt="Ảnh sharp tham chiếu"><figcaption>Sharp · ground truth</figcaption></figure>'
            "</div></article>"
        )

    return (
        '<p class="muted">Các cặp ảnh được lấy trực tiếp từ split test GoPro. '
        "Đây là ảnh dữ liệu tham chiếu, không phải dự đoán của NAFNet.</p>"
        f'<div class="sample-grid">{"".join(cards)}</div>'
    )


def _read_input_baseline(results_directory: Path) -> dict[str, float] | None:
    """Read PSNR/SSIM of the unprocessed blurred input (no-restoration baseline)."""
    path = results_directory / "gopro_test_input_baseline_summary.csv"
    if not path.is_file():
        return None
    with path.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            if row.get("model") == "blur_input":
                try:
                    values = {
                        "images": int(row["images"]),
                        "psnr": float(row["mean_psnr_db"]),
                        "ssim": float(row["mean_ssim"]),
                    }
                except (KeyError, TypeError, ValueError):
                    return None
                if values["images"] > 0 and math.isfinite(values["psnr"]):
                    return values
    return None


def _read_checkpoint_info(checkpoint_path: Path) -> dict[str, float] | None:
    """Return epoch/validation metadata stored in a NAFNet checkpoint, if readable."""
    if not checkpoint_path.is_file():
        return None
    try:
        import torch

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    except Exception:  # torch missing or unreadable checkpoint: report without it
        return None
    if not isinstance(checkpoint, dict):
        return None
    info = {}
    for key in ("epoch", "valid_l1", "valid_psnr"):
        value = checkpoint.get(key)
        if isinstance(value, (int, float)) and math.isfinite(value):
            info[key] = value
    return info or None


def _read_random_forest_details(
    results_directory: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Read the per-class report and confusion matrix written by scripts/visualize.py."""
    tables = []
    for name in (
        "random_forest_classification_report.csv",
        "random_forest_confusion_matrix.csv",
    ):
        path = results_directory / name
        if path.is_file():
            with path.open(newline="", encoding="utf-8-sig") as file:
                tables.append(list(csv.DictReader(file)))
        else:
            tables.append([])
    return tables[0], tables[1]


def _random_forest_details_html(
    class_report: list[dict[str, str]], confusion: list[dict[str, str]]
) -> str:
    if not class_report and not confusion:
        return (
            '<p class="note">Chưa có báo cáo theo lớp; chạy '
            "<code>python scripts/visualize.py</code> sau khi đánh giá.</p>"
        )
    parts = []
    if class_report:
        body = "".join(
            f"<tr><th>{html.escape(row['level'])}</th>"
            + "".join(
                f"<td>{float(row[key]):.4f}</td>"
                for key in ("precision", "recall", "f1_score")
            )
            + f"<td>{html.escape(row['support'])}</td></tr>"
            for row in class_report
        )
        parts.append(
            "<h3>Chỉ số theo lớp</h3>"
            '<div class="table-wrap"><table><thead><tr><th>Mức độ mờ</th>'
            "<th>Precision</th><th>Recall</th><th>F1</th><th>Số ảnh</th></tr></thead>"
            f"<tbody>{body}</tbody></table></div>"
        )
    if confusion:
        levels = [key for key in confusion[0] if key != "true_level"]
        head = "".join(f"<th>Dự đoán: {html.escape(level)}</th>" for level in levels)
        diagonal = ' class="diag"'
        body = "".join(
            f"<tr><th>Thực tế: {html.escape(row['true_level'])}</th>"
            + "".join(
                f"<td{diagonal if level == row['true_level'] else ''}>"
                f"{html.escape(row[level])}</td>"
                for level in levels
            )
            + "</tr>"
            for row in confusion
        )
        parts.append(
            '<h3 style="margin-top:18px">Confusion matrix</h3>'
            f'<div class="table-wrap"><table><thead><tr><th></th>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table></div>"
            '<p class="caption">Ô tô đậm là dự đoán đúng.</p>'
        )
    return "".join(parts)


def _evaluation_findings(
    nafnet_row: dict[str, str] | None,
    baseline: dict[str, float] | None,
    checkpoint_info: dict[str, float] | None,
    class_report: list[dict[str, str]],
) -> str:
    """Build the interpretation paragraphs from the actual numbers."""
    items = []
    epoch = checkpoint_info.get("epoch") if checkpoint_info else None
    epoch_text = (
        f"(checkpoint tốt nhất tại epoch {int(epoch)})" if epoch is not None else "với checkpoint hiện tại"
    )
    if nafnet_row and baseline and int(nafnet_row["images"]) != baseline["images"]:
        items.append(
            f"<p>NAFNet mới được đánh giá trên {html.escape(nafnet_row['images'])} ảnh, "
            f"baseline trên {baseline['images']} ảnh; chưa so sánh được cho tới khi "
            "đánh giá NAFNet trên toàn bộ tập test.</p>"
        )
    elif nafnet_row and baseline:
        delta_psnr = float(nafnet_row["psnr"]) - baseline["psnr"]
        delta_ssim = float(nafnet_row["ssim"]) - baseline["ssim"]
        if delta_psnr >= 0.5 and delta_ssim > 0:
            verdict = "cải thiện chất lượng so với ảnh mờ đầu vào"
        elif delta_psnr > 0 and delta_ssim > 0:
            verdict = (
                "chỉ cải thiện <b>rất nhỏ</b> so với ảnh mờ đầu vào, gần như "
                "trả lại ảnh đầu vào và chưa thực sự khử mờ"
            )
        elif delta_psnr <= 0 and delta_ssim <= 0:
            verdict = (
                "<b>chưa cải thiện</b> so với ảnh mờ đầu vào: ảnh đầu ra còn kém hơn "
                "việc giữ nguyên ảnh mờ"
            )
        else:
            verdict = "cho kết quả lẫn lộn: một chỉ số tăng, một chỉ số giảm so với ảnh mờ đầu vào"
        items.append(
            f"<p><b>NAFNet</b> {epoch_text} {verdict} "
            f"(PSNR {delta_psnr:+.2f} dB, SSIM {delta_ssim:+.4f}).</p>"
        )
        if delta_psnr <= 0.5:
            items.append(
                '<p class="muted">Mô hình được huấn luyện từ đầu (không dùng trọng số '
                "pretrained) nên chưa học đủ ánh xạ khử mờ. Cần huấn luyện "
                "thêm (mặc định 50 epoch, tốt nhất trên GPU) rồi đánh giá lại; kết quả "
                "hiện tại chỉ nên trình bày như một mốc kiểm tra pipeline.</p>"
            )
    elif nafnet_row:
        items.append(
            "<p>Chưa có baseline ảnh mờ nên chưa thể kết luận NAFNet có cải thiện hay "
            "không; chạy <code>python scripts/evaluate_input_baseline.py</code>.</p>"
        )
    else:
        items.append(
            "<p>NAFNet chưa có kết quả trên tập test; chạy "
            "<code>python scripts/evaluate_deblurring.py --method nafnet</code>.</p>"
        )

    if class_report:
        ranked = sorted(class_report, key=lambda row: float(row["f1_score"]))
        weakest, strongest = ranked[0], ranked[-1]
        items.append(
            f"<p><b>Random Forest</b> nhận diện tốt nhất lớp "
            f"<b>{html.escape(strongest['level'])}</b> (F1 {float(strongest['f1_score']):.2f}) "
            f"và kém nhất lớp <b>{html.escape(weakest['level'])}</b> "
            f"(F1 {float(weakest['f1_score']):.2f}). Lớp ở giữa dễ bị nhầm sang hai lớp "
            "bên cạnh vì ranh giới giữa các mức độ mờ là ngưỡng MSE liên tục, không có "
            "khoảng cách rõ ràng.</p>"
        )
    items.append(
        "<p>Random Forest dự đoán mức độ mờ nhẹ/vừa/nặng dựa trên đặc trưng ảnh. "
        "Nhãn tham chiếu được tạo từ MSE của cặp blur/sharp, với ngưỡng chỉ học từ "
        "tập train; đây là nhãn proxy, không phải đánh giá chủ quan của con người.</p>"
        '<p class="muted">Random Forest không khôi phục ảnh; NAFNet mới là thuật toán '
        "tạo ảnh đầu ra đã khử mờ.</p>"
    )
    return "\n    ".join(items)


def _chart(rows: list[dict[str, str]], metric: str) -> str:
    metric_key = {"PSNR": "psnr", "SSIM": "ssim"}[metric]
    rows = [row for row in rows if row[metric_key]]
    if not rows:
        return '<p class="note">Chưa có kết quả để vẽ biểu đồ.</p>'
    width = 720
    label_width = 170
    bar_width = 420
    row_height = 46
    height = 28 + row_height * len(rows)
    values = [float(row[metric_key]) for row in rows]
    scale_max = max(values) * 1.12 if metric == "PSNR" else 1.0
    scale_max = max(scale_max, 1e-9)
    elements = [
        f'<svg class="chart" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="{html.escape(metric)} comparison chart">'
    ]
    for index, row in enumerate(rows):
        y = 12 + index * row_height
        value = float(row[metric_key])
        bar_length = max(2, bar_width * value / scale_max)
        label = html.escape(row.get("label", row["model"]))
        bar_class = "bar baseline" if row["model"] == "blur_input" else "bar"
        value_label = f"{value:.2f} dB" if metric == "PSNR" else f"{value:.3f}"
        elements.append(
            f'<text x="0" y="{y + 21}" class="chart-label">{label}</text>'
            f'<rect x="{label_width}" y="{y}" width="{bar_width}" height="28" '
            'rx="7" class="bar-track"/>'
            f'<rect x="{label_width}" y="{y}" width="{bar_length:.1f}" '
            f'height="28" rx="7" class="{bar_class}"/>'
            f'<text x="{label_width + bar_width + 12}" y="{y + 20}" '
            f'class="chart-value">{value_label}</text>'
        )
    elements.append("</svg>")
    return "\n".join(elements)


def _shell(title: str, active_page: str, body: str) -> str:
    navigation = "\n".join(
        f'<a href="{filename}" class="{"active" if filename == active_page else ""}">'
        f"{html.escape(label)}</a>"
        for filename, label in PAGES
    )
    return f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{html.escape(title)} | Hệ thống khử mờ ảnh</title>
  <style>{STYLES}</style>
</head>
<body>
<main class="layout">
  <div class="topbar"><a class="brand" href="index.html">GOPRO · DEBLUR REPORT</a>
    <nav aria-label="Điều hướng báo cáo">{navigation}</nav></div>
{body.strip()}
  <footer class="footer">Báo cáo dự án xử lý ảnh · Tạo ngày {date.today().strftime("%d/%m/%Y")}</footer>
</main>
</body>
</html>
"""


def _stat(value: str, label: str) -> str:
    return (
        f'<div class="stat"><strong>{html.escape(value)}</strong>'
        f"<span>{html.escape(label)}</span></div>"
    )


def generate_multipage_report(
    results_csv: str | Path = ROOT / "results" / "gopro_test_metrics_summary.csv",
    report_directory: str | Path = REPORT_PATH,
    manifest_path: str | Path = MANIFEST_PATH,
    checkpoint_path: str | Path = NAFNET_CHECKPOINT_PATH,
) -> Path:
    """Generate an index and four linked reports; return the index path."""
    results_csv = Path(results_csv)
    report_directory = Path(report_directory)
    manifest_path = Path(manifest_path)
    checkpoint_path = Path(checkpoint_path)
    rows = _read_results(results_csv)
    split_counts, sequence_count, manifest_warning = _read_dataset_summary(manifest_path)
    total_pairs = sum(split_counts.values())
    nafnet_checkpoint_exists = checkpoint_path.is_file()
    random_forest_checkpoint_exists = RANDOM_FOREST_CHECKPOINT_PATH.is_file()

    report_directory.mkdir(parents=True, exist_ok=True)

    overview_body = f"""
  <header class="hero"><span class="eyebrow">MÔ HÌNH CHÍNH · DEEP LEARNING</span>
    <h1>NAFNet — khôi phục ảnh mờ GoPro</h1>
    <p>NAFNet khôi phục ảnh mờ; Random Forest phân loại mức độ mờ qua các đặc trưng ảnh.</p>
    <div class="pills"><span class="pill">GoPro Large</span>
      <span class="pill">NAFNet · khử mờ</span>
      <span class="pill">Random Forest · phân loại mức độ mờ</span>
      <span class="pill">PSNR · SSIM · Macro F1</span></div>
  </header>
  <section><h2>Vai trò thuật toán</h2>
    <div class="grid">
      <div class="stat"><strong>NAFNet</strong><span>khôi phục ảnh mờ thành ảnh nét</span></div>
      <div class="stat"><strong>Random Forest</strong><span>phân loại mức độ mờ nhẹ, vừa hoặc nặng</span></div>
    </div>
    <p class="note {"ok" if nafnet_checkpoint_exists and random_forest_checkpoint_exists else ""}">
      {"Đã tìm thấy checkpoint của cả hai thuật toán." if nafnet_checkpoint_exists and random_forest_checkpoint_exists else "Chưa tìm thấy đầy đủ checkpoint; chỉ hiển thị kết quả của thuật toán đã được đánh giá."}
    </p>
  </section>
  <section><h2>Dữ liệu dự án</h2>
    <div class="grid">
      {_stat(str(total_pairs) if total_pairs else "—", "cặp ảnh trong manifest")}
      {_stat(str(split_counts.get("train", "—")), "cặp train")}
      {_stat(str(split_counts.get("valid", "—")), "cặp validation")}
      {_stat(str(split_counts.get("test", "—")), "cặp test")}
    </div>
  </section>
  <section><h2>Các phần trình bày</h2><div class="grid">
    <a class="link-card" href="01_data_report.html"><b>01 · Dữ liệu</b><span>GoPro, ghép cặp ảnh và chia tập.</span></a>
    <a class="link-card" href="02_feature_pipeline_report.html"><b>02 · Pipeline</b><span>Khôi phục ảnh và phân loại độ mờ.</span></a>
    <a class="link-card" href="03_model_training_report.html"><b>03 · Huấn luyện</b><span>NAFNet và Random Forest.</span></a>
    <a class="link-card" href="04_model_evaluation_report.html"><b>04 · Đánh giá</b><span>Chỉ số khôi phục và phân loại.</span></a>
  </div></section>
"""

    split_rows = "\n".join(
        f"<tr><td>{label}</td><td>{split_counts.get(key, 0):,}</td></tr>"
        for key, label in (("train", "Train"), ("valid", "Validation"), ("test", "Test"))
    )
    data_warning = (
        f'<p class="note">{html.escape(manifest_warning)}</p>'
        if manifest_warning
        else f'<p class="note ok">Manifest có {sequence_count} sequence (tính riêng theo từng split); '
        "các ảnh blur/sharp được ghép theo cùng tên tệp.</p>"
    )
    data_body = f"""
  <header class="hero"><span class="eyebrow">01 · DATA REPORT</span>
    <h1>Dữ liệu GoPro Large</h1>
    <p>Dữ liệu GoPro dùng để huấn luyện NAFNet và Random Forest, đồng thời đánh giá trên tập test.</p>
  </header>
  <section><h2>Phân chia dữ liệu</h2>
    <div class="table-wrap"><table><thead><tr><th>Tập dữ liệu</th><th>Số cặp ảnh</th></tr></thead>
      <tbody>{split_rows}<tr><th>Tổng</th><th>{total_pairs:,}</th></tr></tbody>
    </table></div>{data_warning}
    <p class="muted">Nguồn manifest: <code>{html.escape(str(manifest_path))}</code>.</p>
  </section>
  <section><h2>Cấu trúc mỗi cặp</h2><div class="steps">
    <div class="step"><b>Blur</b> — ảnh đầu vào bị nhòe chuyển động.</div>
    <div class="step"><b>Sharp</b> — ảnh mục tiêu tương ứng, dùng làm ground truth.</div>
    <div class="step"><b>Blur gamma</b> — biến thể ảnh mờ được lưu trong dataset; pipeline hiện tại dùng thư mục blur.</div>
  </div></section>
  <section><h2>Quy tắc sử dụng</h2>
    <p>Train và validation được tách theo sequence; tập test giữ riêng để đánh giá NAFNet và độ chính xác phân loại của Random Forest.</p>
    <p class="muted">Các số lượng trên được đọc trực tiếp từ manifest khi tạo báo cáo.</p>
  </section>
"""

    pipeline_body = """
  <header class="hero"><span class="eyebrow">02 · NAFNET PIPELINE</span>
    <h1>Pipeline NAFNet và Random Forest</h1>
    <p>NAFNet trực tiếp khôi phục ảnh; Random Forest phân loại mức độ mờ và không tạo ảnh đã khử mờ.</p>
  </header>
  <section><h2>Luồng dữ liệu</h2><div class="steps">
    <div class="step"><b>1. Đọc cặp ảnh</b> — ảnh RGB blur/sharp được chuẩn hóa về [0, 1].</div>
    <div class="step"><b>2. Crop train</b> — crop ngẫu nhiên 256×256 đồng bộ cho ảnh blur/sharp; validation dùng toàn ảnh.</div>
    <div class="step"><b>3. NAFNet</b> — encoder-decoder có NAFBlock, SimpleGate và simplified channel attention dự đoán ảnh khôi phục.</div>
    <div class="step"><b>4. Random Forest</b> — trích đặc trưng độ sáng, Laplacian và gradient để phân loại mức độ mờ.</div>
    <div class="step"><b>5. Đánh giá</b> — dùng PSNR/SSIM cho NAFNet và accuracy/macro-F1 cho Random Forest.</div>
  </div></section>
  <section><h2>Đầu vào và đầu ra mô hình</h2>
    <pre>restored = clamp(NAFNet(blur), 0, 1)
blur_level = RandomForest(features(blur))</pre>
    <p>Phân loại của Random Forest là thông tin mức độ mờ, không phải đầu ra khử mờ và không được so sánh với NAFNet bằng PSNR/SSIM.</p>
    <p class="muted">Huấn luyện: <code>scripts/train_nafnet.py</code> và <code>scripts/train_blur_classifier.py</code>; đánh giá: <code>scripts/evaluate_deblurring.py</code>.</p>
  </section>
"""

    checkpoint_text = (
        f"Đã tìm thấy checkpoint NAFNet: {checkpoint_path} ({checkpoint_path.stat().st_size:,} bytes)."
        if nafnet_checkpoint_exists
        else f"Chưa có checkpoint NAFNet tại {checkpoint_path}; mô hình chính chưa được xác nhận đã huấn luyện."
    )
    training_body = f"""
  <header class="hero"><span class="eyebrow">03 · MODEL TRAINING REPORT</span>
    <h1>Huấn luyện mô hình chính: NAFNet</h1>
    <p>NAFNet được huấn luyện để khử mờ; Random Forest học phân loại ba mức độ mờ từ đặc trưng ảnh.</p>
  </header>
  <section><h2>Kiến trúc NAFNet</h2>
    <div class="grid">
      {_stat("Width 32", "số kênh nền")}
      {_stat("12", "middle NAF blocks")}
      {_stat("2, 2, 4, 8", "encoder blocks")}
      {_stat("2, 2, 2, 2", "decoder blocks")}
      {_stat("SimpleGate", "gating")}
      {_stat("SCA", "channel attention")}
    </div>
  </section>
  <section><h2>Cấu hình huấn luyện trong mã nguồn</h2>
    <div class="grid">
      {_stat("50", "epochs mặc định")}
      {_stat("1", "batch size mặc định")}
      {_stat("256 × 256", "crop train")}
      {_stat("0.001", "learning rate")}
      {_stat("AdamW", "optimizer")}
      {_stat("L1", "loss")}
    </div>
    <p>Seed mặc định: 42. Checkpoint tốt nhất được chọn theo validation L1.</p>
  </section>
  <section><h2>Checkpoint</h2>
    <p class="note {"ok" if nafnet_checkpoint_exists else ""}">{html.escape(checkpoint_text)}</p>
    <p>Đường dẫn mặc định: <code>weights/NAFNet-GoPro-width32.pth</code>.</p>
  </section>
  <section><h2>Random Forest</h2>
    <p>300 cây quyết định, trọng số lớp cân bằng và seed 42. Nhãn mức độ mờ được tạo từ MSE giữa ảnh blur/sharp; ngưỡng phân loại lấy từ tập train.</p>
    <p>Đường dẫn checkpoint: <code>checkpoints/random_forest_blur_classifier.joblib</code>.
    {"Đã tìm thấy checkpoint." if random_forest_checkpoint_exists else "Chưa có checkpoint; cần huấn luyện trước khi phân loại."}</p>
  </section>
  <section><h2>Lệnh chạy</h2>
    <pre>python scripts/train_nafnet.py --epochs 50 --device auto
python scripts/train_blur_classifier.py
python scripts/evaluate_deblurring.py --method both</pre>
    <p class="muted">Lệnh hướng dẫn; checkpoint và kết quả chỉ được xác nhận khi file thực tế tồn tại.</p>
  </section>
"""

    def summary_cells(row: dict[str, str] | None) -> str:
        if row is None:
            return "<td>Chưa đánh giá</td>" * 6
        return "".join(
            f"<td>{html.escape(row[key]) if row[key] else '—'}</td>"
            for key in (
                "images",
                "psnr",
                "ssim",
                "accuracy",
                "macro_f1",
                "inference_ms",
            )
        )

    nafnet_row = next((row for row in rows if row["model"] == "nafnet"), None)
    random_forest_row = next(
        (row for row in rows if row["model"] == "random_forest"), None
    )
    nafnet_status = (
        "Đã đánh giá"
        if nafnet_row
        else "Có checkpoint · chưa đánh giá"
        if nafnet_checkpoint_exists
        else "Chưa có checkpoint"
    )
    random_forest_status = (
        "Đã đánh giá"
        if random_forest_row
        else "Có checkpoint · chưa đánh giá"
        if random_forest_checkpoint_exists
        else "Chưa có checkpoint"
    )
    results_directory = results_csv.parent
    baseline = _read_input_baseline(results_directory)
    checkpoint_info = _read_checkpoint_info(checkpoint_path)
    class_report, confusion = _read_random_forest_details(results_directory)
    epoch = checkpoint_info.get("epoch") if checkpoint_info else None
    if nafnet_row and epoch is not None:
        nafnet_status = f"Đã đánh giá · checkpoint epoch {int(epoch)}"

    table_rows = []
    if baseline:
        table_rows.append(
            "<tr><th>Ảnh mờ đầu vào · baseline (không xử lý)</th><td>Mốc so sánh</td>"
            f"<td>{baseline['images']}</td><td>{baseline['psnr']:.4f}</td>"
            f"<td>{baseline['ssim']:.4f}</td><td>—</td><td>—</td><td>—</td></tr>"
        )
    table_rows += [
        "<tr><th>NAFNet · khử mờ</th>"
        f"<td>{nafnet_status}</td>{summary_cells(nafnet_row)}</tr>",
        "<tr><th>Random Forest · phân loại mức độ mờ</th>"
        f"<td>{random_forest_status}</td>{summary_cells(random_forest_row)}</tr>",
    ]
    model_rows = "\n".join(table_rows)

    def delta_span(value: float, digits: int, unit: str = "") -> str:
        css = "delta-up" if value > 0 else "delta-down"
        return f'<span class="{css}">{value:+.{digits}f}{unit}</span>'

    if nafnet_row and baseline and int(nafnet_row["images"]) == baseline["images"]:
        delta_note = (
            '<p class="note">So với ảnh mờ đầu vào, NAFNet thay đổi PSNR '
            f"{delta_span(float(nafnet_row['psnr']) - baseline['psnr'], 2, ' dB')} và SSIM "
            f"{delta_span(float(nafnet_row['ssim']) - baseline['ssim'], 4)}. "
            "Mô hình chỉ có ích khi cả hai giá trị dương.</p>"
        )
    else:
        delta_note = ""

    if checkpoint_info:
        details = []
        if "epoch" in checkpoint_info:
            details.append(
                f"checkpoint tốt nhất (valid L1 thấp nhất) lưu tại <b>epoch {int(checkpoint_info['epoch'])}</b>"
            )
        if "valid_psnr" in checkpoint_info:
            details.append(f"valid PSNR {checkpoint_info['valid_psnr']:.2f} dB")
        if "valid_l1" in checkpoint_info:
            details.append(f"valid L1 {checkpoint_info['valid_l1']:.4f}")
        checkpoint_note = (
            '<p class="muted">Checkpoint NAFNet: ' + ", ".join(details) + ".</p>"
        )
    else:
        checkpoint_note = ""

    chart_rows = []
    if baseline:
        chart_rows.append(
            {
                "model": "blur_input",
                "label": "Ảnh mờ (baseline)",
                "psnr": f"{baseline['psnr']:.4f}",
                "ssim": f"{baseline['ssim']:.4f}",
            }
        )
    if nafnet_row:
        chart_rows.append({**nafnet_row, "label": "NAFNet"})
    findings = _evaluation_findings(nafnet_row, baseline, checkpoint_info, class_report)
    random_forest_details = _random_forest_details_html(class_report, confusion)
    summary_note = (
        "Chưa có kết quả NAFNet hoặc Random Forest trên tập test."
        if not rows
        else f"Kết quả được đọc từ <code>{html.escape(results_csv.name)}</code>."
    )
    dataset_gallery = _dataset_gallery(manifest_path)
    evaluation_body = f"""
  <header class="hero"><span class="eyebrow">04 · MODEL EVALUATION REPORT</span>
    <h1>Đánh giá NAFNet và Random Forest</h1>
    <p>NAFNet được đánh giá chất lượng ảnh khôi phục; Random Forest được đánh giá khả năng phân loại mức độ mờ.</p>
  </header>
  <section><h2>Kết quả trên tập test</h2>
    <div class="table-wrap"><table><thead><tr><th>Thuật toán / nhiệm vụ</th><th>Trạng thái</th><th>Số ảnh</th><th>PSNR (dB) ↑</th><th>SSIM ↑</th><th>Accuracy ↑</th><th>Macro F1 ↑</th><th>Latency (ms/ảnh) ↓</th></tr></thead>
      <tbody>{model_rows}</tbody>
    </table></div>
    <p class="note">{summary_note}</p>
    {delta_note}
    {checkpoint_note}
    <p class="muted">PSNR/SSIM chỉ áp dụng cho ảnh NAFNet; accuracy/macro-F1 chỉ áp dụng cho Random Forest. Hai thuật toán giải quyết đầu ra khác nhau nên không xếp hạng bằng một chỉ số chung. Baseline là PSNR/SSIM của chính ảnh mờ so với ảnh sharp: NAFNet phải vượt mốc này mới được coi là khử mờ.</p>
  </section>
  <section><h2>PSNR: NAFNet so với ảnh mờ đầu vào</h2>{_chart(chart_rows, "PSNR")}</section>
  <section><h2>SSIM: NAFNet so với ảnh mờ đầu vào</h2>{_chart(chart_rows, "SSIM")}</section>
  <section><h2>Random Forest: phân loại mức độ mờ</h2>
    {random_forest_details}
  </section>
  <section><h2>Ảnh đối chiếu từ dataset GoPro</h2>
    <p>Ảnh mờ và ảnh sharp được ghép theo cùng sequence, filename từ tập test.</p>
    {dataset_gallery}
  </section>
  <section><h2>Diễn giải</h2>
    {findings}
  </section>
"""

    contents = {
        "index.html": ("Tổng quan", overview_body),
        "01_data_report.html": ("Báo cáo dữ liệu", data_body),
        "02_feature_pipeline_report.html": ("Báo cáo feature pipeline", pipeline_body),
        "03_model_training_report.html": ("Báo cáo huấn luyện mô hình", training_body),
        "04_model_evaluation_report.html": ("Báo cáo đánh giá mô hình", evaluation_body),
    }
    for filename, (title, body) in contents.items():
        (report_directory / filename).write_text(
            _shell(title, filename, body),
            encoding="utf-8",
        )
    return report_directory / "index.html"


if __name__ == "__main__":
    report_path = generate_multipage_report()
    print(f"HTML report saved to: {report_path.relative_to(ROOT)}")
