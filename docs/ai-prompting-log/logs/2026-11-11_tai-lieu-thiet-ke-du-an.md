# Write the README, Project Design Document, and Wiener Filter Experiment

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-11-11
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** Documentation
- **Log Type:** Reconstructed

## 1. Objective

Complete the documentation: usage instructions, system design, and a record of the Wiener Filter experiment.

## 2. Prompt

```text
Rewrite README.md in Vietnamese: introduction, data, directory structure,
installation, training, evaluation, reporting, and testing. Use PowerShell syntax for commands.
```

```text
Write docs/description/project_design.md describing the deblurring system design:
data flow, modules, inputs/outputs, and evaluation metrics.
```

```text
Add an experiment section to the Wiener Filter documentation: setup, PSNR/SSIM results, and limitations.
```

## 3. AI Response (Summary)

- Generated a README with a numbered section structure.
- Generated `project_design.md` (about 210 lines) and the Wiener experiment section (about 50 lines).

## 4. Applied Results

- Commit: `cbd2105`, `9fd6fe3`, `2bab332`

## 5. Verification

- [x] Cross-checked the metrics in the documentation against the result CSV file
- [x] Tried the commands in the README

## 6. Comments

AI tends to write generic text; real metrics should be included in the prompt or checked afterward.
