# EDA and Super-Resolution Data Preparation

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-11-07
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** Data
- **Log Type:** Reconstructed

## 1. Objective

At the beginning, the project concerned super-resolution. It required an exploratory data analysis (EDA) script and data preparation for this task.

## 2. Prompt

```text
Write a Python script, data/scripts/eda.py, to analyze the super-resolution image dataset from the CSV file:
report the number of images, dimensions, aspect ratios, brightness distribution, and plot charts.
Update data/README.md with run instructions.
```

```text
Write a data preparation script that reads the CSV, splits train/validation/test, and saves the manifest.
```

## 3. AI Response (Summary)

- Generated `data/scripts/eda.py` (about 430 lines) with statistics and plotting functions.
- Added instructions to `data/README.md`.

## 4. Applied Results

- Commit: `d9170f1`, `010f94a`
- This work was later discarded when the team switched to the GoPro deblurring problem.

## 5. Verification

- [x] Ran the script on real data and reviewed the output charts

## 6. Comments

AI quickly generated repetitive EDA code, but because the topic changed, most of the code was not reused. The project topic should be finalized before generating substantial code.
