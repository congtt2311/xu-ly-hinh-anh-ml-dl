# AI Prompting Log

This directory records uses of AI tools (Claude, ChatGPT, Copilot, etc.) during the project. Its purposes are:

- **Transparency:** clearly identify which parts received AI assistance and which were completed by the team.
- **Reproducibility:** save prompts so they can be repeated or improved later.
- **Evaluation:** document whether AI results were verified, modified, or discarded.

## Structure

```text
docs/ai-prompting-log/
├── README.md              # Guide (this file)
├── TEMPLATE.md            # Template for a log entry
└── logs/
    └── YYYY-MM-DD_<topic>.md
```

Each AI-assisted work session is stored in a file under `logs/`, named with the date and a short topic, for example `2026-12-04_nafnet-training.md`.

## Logging Rules

1. Copy `TEMPLATE.md` into `logs/` and rename it according to the convention above.
2. Record the main prompt **verbatim**; long prompts may be shortened, but their meaning must be preserved.
3. Summarize the AI's response; the full response does not need to be pasted.
4. Record the **affected files/commits** so they can be checked against Git history.
5. Always include a **verification** section: whether tests were run, metrics were compared, or the generated code was reviewed.
6. Do not record passwords, tokens, API keys, or personal information in the log.

## Log Types

- **Verbatim:** recorded while the work was in progress, with the prompt copied exactly as submitted.
- **Reconstructed:** written afterward based on Git history (commits containing `Co-authored-by: Copilot`). The prompt conveys the main intent only and is not verbatim.

From 2026-12-04 onward, the team records logs verbatim.

## Table of Contents

| Date | Topic | Tool | Type | Commit | Log file |
|---|---|---|---|---|---|
| 2026-11-07 | EDA and super-resolution data preparation | GitHub Copilot | Reconstructed | `d9170f1`, `010f94a` | [link](logs/2026-11-07_eda-du-lieu-super-resolution.md) |
| 2026-11-08 | Switch to GoPro deblurring and compare models | GitHub Copilot | Reconstructed | `fa92c37` | [link](logs/2026-11-08_chuyen-sang-gopro-deblurring.md) |
| 2026-11-09 | Clean up and move NAFNet into `models/algorithms` | GitHub Copilot | Reconstructed | `e983760`, `9b61c74` | [link](logs/2026-11-09_don-dep-va-to-chuc-nafnet.md) |
| 2026-11-10 | Fix the deblurring pipeline, select NAFNet as the main model, and add an HTML report | GitHub Copilot | Reconstructed | `7413740`, `87d6cdf`, `ec29462` | [link](logs/2026-11-10_sua-pipeline-va-bao-cao-html.md) |
| 2026-11-11 | README, project design, and Wiener experiment | GitHub Copilot | Reconstructed | `cbd2105`, `9fd6fe3`, `2bab332` | [link](logs/2026-11-11_tai-lieu-thiet-ke-du-an.md) |
| 2026-11-11 | Fix input range for model evaluation | GitHub Copilot | Reconstructed | `dff039b` | [link](logs/2026-11-11_sua-mien-gia-tri-danh-gia.md) |
| 2026-12-03 | Refactor around NAFNet and Random Forest | GitHub Copilot | Reconstructed | `c1cbb2d` | [link](logs/2026-12-03_tai-cau-truc-nafnet-random-forest.md) |
| 2026-12-04 | Improve the NAFNet and Random Forest pipeline | GitHub Copilot | Reconstructed | `159deb3` | [link](logs/2026-12-04_cai-thien-pipeline.md) |
| 2026-12-04 | Create the AI prompting log directory | Claude Code | Verbatim | — | [link](logs/2026-12-04_tao-thu-muc-prompting-log.md) |
| 2026-12-04 | Write and run EDA for GoPro | Claude Code | Verbatim | — | [link](logs/2026-12-04_eda-gopro.md) |
| 2026-12-07 | Save training history, use early stopping, and resume from a checkpoint | Claude | Verbatim | — | [link](logs/2026-12-07_lich-su-huan-luyen-va-dung-som.md) |
