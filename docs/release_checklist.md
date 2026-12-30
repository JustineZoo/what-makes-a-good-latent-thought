# Release checklist

**Hold the submission package.** Use the [evidence log](../results_log.md) for active metrics and [protocol notes](codi_protocol.md) for the controlled CODI baseline.

### Read-only review on December 29

The public checkout at `f818f01a36a906b0bb1d89d429ec70d362e3021d` remains unchanged.

| Surface | Evidence | Release decision |
| --- | --- | --- |
| File text | The source scanner returned no matches. Across all 106 tracked files the additional case-insensitive scan matched only generic scheduler patterns in `.gitignore:21–22`. | Review these exclusions when assembling the package. |
| History | Author and committer metadata retain an identifying name or email in all 69 reachable commits. | DEFERRED to final anonymous packaging. Preserve development history. |
| Links and credit | No literal HTTP(S) addresses appeared in tracked text. Dataset and model handles remain. Public `README.md:159–164` uses a checkpoint placeholder. | DEFERRED pending access testing and attribution review. |
| Report and figures | The local report still contains historical comparisons on pages 2 and 6–9. The plotting code can substitute embedded values. | BLOCKED until approved cells replace the historical inputs. |

Before using either README, check the [scoring exclusions](../results_log.md#scoring-exclusions) and [selection history](offline_provenance.md#selection-and-source-history). No anonymous build, external checkpoint or live scheduler status was certified by this review.

- **File text** — scan tracked files case-insensitively with the repository rule. The public tree contains generic scheduler ignore patterns in `.gitignore`. Keep cluster paths, logs, identifiers and exploratory studies out of public code.
- **Git history — DEFERRED** — author and committer names and email remain in history. Preserve them during development. Review the final anonymous distribution separately.
- **External links and credit — DEFERRED** — verify the anonymous checkpoint location and access from a clean account, resolve attribution and upstream credit links, and check every required file against `configs/checkpoints.json`. A local smoke test does not establish remote availability.
- **Figures and reports — BLOCKED** — exclude existing `figures/report.pdf`, local figure exports, old archived TeX tables and pre-fix derived JSON constants. Regenerate only after complete matched seeds, timing and EOS probe artifacts pass the plot input checks. Recheck validation-only selection, ProsQA shortcut failure and the incomplete CODI cohort. External drafts, slides, sent mail and Overleaf remain unverified.
- **Evidence gates** — run `python scripts/verify_results_log.py --check-sacct --pre-run` on the artifact host. `--source-only` is advisory for missing artifacts. The pre-commit hook uses that mode on the staged log. Explicitly retired missing headers remain unverified. A passing structural check alone cannot certify a paper claim.
- **Weight checks** — require full-split saved-weight evaluation before claiming exact reproduction. Separate batch-one timing from accuracy rescoring, and retain per-example outputs, split identity, device, precision and executed flags.
