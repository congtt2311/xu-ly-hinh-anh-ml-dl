# Improve the NAFNet and Random Forest Pipeline

> **Reconstructed log entry.** Written after the work, based on Git history (commits containing `Co-authored-by: Copilot`). The prompt restates the intent and is **not verbatim**.

- **Date:** 2026-12-04
- **Participant:** Trương Thành Công
- **AI Tool:** GitHub Copilot
- **Category:** NAFNet / Random Forest
- **Log Type:** Reconstructed

## 1. Objective

Installing BasicSR on Windows failed; CPU training of NAFNet consumed a lot of RAM and showed no visible progress.

## 2. Prompt

```text
Remove the BasicSR dependency: package the NAFNet architecture in models/algorithms/nafnet_arch.py
(including the original license) and update train_nafnet.py and NAFNet.py to import from it.
```

```text
Optimize train_nafnet.py for CPU: add --num-threads (default 4), use a tqdm progress bar,
and print the time for each epoch. In gopro_dataset.py, crop images before converting them to floating-point tensors to reduce RAM usage.
```

```text
Write tests for nafnet_arch (output dimensions), gopro_dataset (cropping and pairing blur/sharp images), and evaluate_deblurring.
```

## 3. AI Response (Summary)

- Added `nafnet_arch.py` and `NAFNET_LICENSE.txt`; removed BasicSR from `requirements.txt`.
- Updated the dataset crop/conversion order and added `--num-threads` and `tqdm`.
- Added three new test files.

## 4. Applied Results

- Commit: `159deb3`

## 5. Verification

- [x] Ran `python -m pytest -q`
- [x] Ran one CPU epoch to check RAM usage and speed

## 6. Comments

When copying an open-source architecture, retain the license file. Full CPU training still takes several days.
