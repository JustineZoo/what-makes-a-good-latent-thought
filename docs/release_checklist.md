# Release checklist

**Hold the submission package.** Use the [evidence log](../results_log.md) for active metrics and [protocol notes](codi_protocol.md) for the controlled CODI baseline.

- **File text** — scan tracked files case-insensitively with the repository rule. The public tree contains generic scheduler ignore patterns in `.gitignore`. Keep cluster paths, logs, identifiers and exploratory studies out of public code.
- **Git history — DEFERRED** — author and committer names and email remain in history. Preserve them during development. Review the final anonymous distribution separately.
- **External links and credit — DEFERRED** — verify the anonymous checkpoint location and access from a clean account, resolve attribution and upstream credit links, and check every required file against `configs/checkpoints.json`. A local smoke test does not establish remote availability.
- **Figures and reports — BLOCKED** — exclude existing `figures/report.pdf`, local figure exports, old archived TeX tables and pre-fix derived JSON constants. Regenerate only after complete matched seeds, timing and EOS probe artifacts pass the plot input checks. Recheck validation-only selection, ProsQA shortcut failure and the incomplete CODI cohort. External drafts, slides, sent mail and Overleaf remain unverified.
- **Evidence gates** — run `python scripts/verify_results_log.py --check-sacct --pre-run` on the artifact host. `--source-only` is advisory for missing artifacts. The pre-commit hook uses that mode on the staged log. Explicitly retired missing headers remain unverified. A passing structural check alone cannot certify a paper claim.
- **Weight checks** — require full-split saved-weight evaluation before claiming exact reproduction. Separate batch-one timing from accuracy rescoring, and retain per-example outputs, split identity, device, precision and executed flags.
