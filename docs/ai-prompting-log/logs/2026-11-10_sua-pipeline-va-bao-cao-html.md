# Fix the Deblurring Pipeline, Select NAFNet as the Main Model, and Add an HTML Report

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-11-10
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** NAFNet / Evaluation / Report
- **Log Type:** Reconstructed

## 1. Objective

The evaluation pipeline failed after switching to the GoPro manifest; the project needed a report that presented results and a demo image gallery.

## 2. Prompt

```text
evaluate.py is using GoProDataset and the old TEST_PATH. Update it to read from the manifest,
add --manifest, --limit, and --patch-size (0 = original image) parameters, and check negative values.
```

```text
Write generate_report.py and src/report.py to generate a multi-page HTML report covering:
data, feature pipeline, training, and evaluation. The report must not claim
that training occurred if no checkpoint is found.
```

```text
Set NAFNet as the main deblurring model in the config and report.
Add a --demo option to evaluate_deblurring.py that exports an HTML gallery of blur/result/sharp images.
```

## 3. AI Response (Summary)

- Updated `evaluate.py`, `config.py`, and `scripts/gopro_dataset.py`.
- Generated five HTML pages in `docs/report/` and the demo gallery function.

## 4. Applied Results

- Commit: `7413740`, `87d6cdf`, `ec29462`

## 5. Verification

- [x] Ran evaluation with a small `--limit`
- [x] Opened the HTML report in a browser

## 6. Comments

Explicitly requiring the report not to claim results without a checkpoint prevented fabricated metrics.
