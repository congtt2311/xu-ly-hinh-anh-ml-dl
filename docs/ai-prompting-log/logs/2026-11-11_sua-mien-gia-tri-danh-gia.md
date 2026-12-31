# Fix the Input Range Used During Model Evaluation

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-11-11
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** Evaluation
- **Log Type:** Reconstructed

## 1. Objective

NAFNet's PSNR was unusually low. Input normalization was suspected to differ incorrectly across models.

## 2. Prompt

```text
NAFNet's PSNR is much lower than reported. Inspect predict_nafnet and predict_deblurgan
in scripts/evaluate_deblurring.py: does each model expect input in [0,1] or [-1,1]?
Fix the issue and add a test.
```

```text
Review the documentation and HTML report so they match the current command-line parameter (--method both).
```

## 3. AI Response (Summary)

- Identified that `mul(2).sub(1)` (conversion to [-1,1]) was incorrectly applied to NAFNet; NAFNet uses [0,1], while DeblurGAN uses [-1,1].
- Applied the conversion in the correct prediction function and added a test in `tests/test_evaluate_deblurring.py`.
- Changed `--method all` to `--method both` in the report.

## 4. Applied Results

- Commit: `dff039b`

## 5. Verification

- [x] Ran `python -m pytest -q`
- [x] Re-evaluated several test images; PSNR increased to a reasonable level

## 6. Comments

A specific symptom description (abnormally low PSNR) and the identified suspicious function helped AI find the bug quickly.
