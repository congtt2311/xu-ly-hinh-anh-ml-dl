# Switch the Project to GoPro Deblurring and Model Comparison

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-11-08
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** Data / Evaluation
- **Log Type:** Reconstructed

## 1. Objective

Switch the project to motion deblurring with the GoPro dataset, prepare the data, and create a comparison framework for the models added by the team (Wiener Filter, DeblurGAN, and NAFNet).

## 2. Prompt

```text
The project is switching to the motion-deblurring task with the GoPro Large dataset.
Write a script that creates a manifest of blur/sharp image pairs organized by train/test split,
and a script that compares deblurring models using PSNR and SSIM.
```

```text
Clean up the old super-resolution data and documentation files (SRCNN, SRGAN, VDSR) that are no longer used.
```

## 3. AI Response (Summary)

- Proposed a CSV manifest structure (blur path, sharp path, split).
- Generated shared PSNR/SSIM evaluation code for multiple methods.
- Listed old files that could be deleted.

## 4. Applied Results

- Commit: `fa92c37`, `1adbf7d`, `c492c3b`

## 5. Verification

- [x] Verified that the number of image pairs in the manifest matches the data directories
- [x] Reviewed the file list before deletion

## 6. Comments

The file list proposed for deletion should be manually checked to avoid losing other members' documentation.
