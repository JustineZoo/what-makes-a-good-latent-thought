# Results Log

## Claim Ledger

**Queue snapshot.** The December 29 offline reviews left the December 28 job snapshot unchanged. See [probe checks](#probe-width-comparison), [M3 headers](#m3-checkpoint-headers) and [training budgets](#m3-training-budgets). Refresh the scheduler register before relying on job states.

**No M3 answer has completed the three-seed bs=1 execution review.**

**[VERIFIED — CURRENT] GSM8K-Aug nonempty step counts.** CPU recount, job 1164501 ([evidence](configs/reviewed_metrics.json), `outputs/verification_20261228_1919/track_a/outputs/track_a_data_audit.json`). The verifier counts nonblank steps over all rows in the offline split, retaining duplicates and zero-step rows. The training prefix overlaps the training split. This covers counts only. Counts do not establish token identity or trained LoRA targets.

- `train_full` gives 1,001,846 steps over 385,620 examples (2.60 per example).
- `train_5000` gives 12,968 steps over 5,000 examples (2.59 per example).
- `validation` gives 1,573 steps over 500 examples (3.15 per example).
- `test` gives 4,282 steps over 1,319 examples (3.25 per example).

**[VERIFIED — CURRENT] [Frozen BBH replay](#frozen-bbh-replay) only.** The CPU replay reproduced the saved masks and prediction hashes. Accuracy requires the full five-object state after the last swap. Intermediate states are excluded. The three positions identify distinct checkpoint files. Their training seed and update count are absent from the weights. Do not infer training provenance, historical GPU parity or transfer.

**Historical calculations checked separately.** The CPU review covers the [saved prediction checks](#saved-prediction-checks), Table 8c paired decisions, Table 8d correctness transitions, Table 8e regraded intervention decisions and Table 8f edit-label counts only. Original implementations and causal interpretations remain unverified.

The [review register](configs/reviewed_metrics.json) separates CPU checks, pilot results and three-seed cohorts. [REVIEW DUE] means all producers finished and a decision is outstanding. A reviewed replacement applies only to the named measure in the ledger. Historical cells retain their original values.

**How to read the status column.** Only [VERIFIED — CURRENT] cells in the claim ledger can be cited as current. [VERIFIED — CALCULATION ONLY] covers arithmetic on the named inputs. An artifact tag describes the source. A PASS in a gate column describes that gate alone.

- **Replacement queued** and **verification in progress** identify pending and running jobs for the named measures. Follow the job IDs in the register for split and seed coverage.
- **Unverified — unscheduled** means no active replacement or review job for that scope. Rescoring and independent reruns can support a calculation while the original implementation remains unverified.
- **Blocked** means that a failed gate, shortcut or unresolved disagreement prevents reuse. No job can promote its own result by finishing.

Start with the [recorded measurements](#recorded-measurements) for the original experiments. Use the [per-seed replacement register](#active-replacements) for the current implementation. Check the [queue](#current-queue-snapshot-2026-12-28) for dependencies.

| Scope | Evidence and interpretation | Current status |
| --- | --- | --- |
| Tables 1–4 | Probe recovery, depth controls, data audit and C1 measurements | [PARTIAL] [Table 1 mismatch](#unified-probe-replay). Original evaluator revisions unverified. See the [CPU replication](#frozen-bbh-replay) and [frozen evaluations](#earlier-frozen-weight-replays). |
| Tables 5–6 | M1 recovery and generator accuracy measure different stages. M2 compares generators at similar latent counts. | [PARTIAL] Historical pilots. The recorded failed reconstruction gates remain blocked. |
| Tables 7–8 | ProntoQA v2 and GSM8K frozen-weight answers and timing | [Replacement jobs by measure](#active-replacements). Historical probes remain separate. |
| ProsQA | Prompt-only shortcuts exceeded the audit threshold | BLOCKED for reasoning claims. |
| CODI | [HOLD] [Preflight review](docs/codi_protocol.md#preflight-decision) found training recipe differences in v2 | [GSM8K v2 jobs](#active-replacements). No pooled v1 or legacy comparison. |
| Tables 8a–8f | Exploratory diagnostic subsets | [POST-PLAN EXTENSION] Other slices remain [archived](results_log_archive.md#pre-certification-snapshot-1624a13) and unverified. |

### Offline evidence review

The [offline checks](docs/codi_protocol.md#offline-evidence-review) use the [recorded inputs and results](configs/offline_review.json). The checks cover historical files including diagnostic and superseded experiments. They grant no training, execution or queue approval.

- [VERIFIED — CALCULATION ONLY] Checked 571 file hashes and 523 score summaries for full denominators, integer answer counts and error totals. Regraded 1,415 saved examples, five per selected summary, including repeated inputs. Agreement on this subset cannot establish full prediction parity.
- The recorded dev step threshold of 95% gives 28 passing and 4 failing codec gates. Checked step and problem denominators for 31 generator traces and 30 EOS probe summaries. This checks consistency of reported rates, without re-decoding those traces.
- Recomputed elapsed milliseconds per example and theoretical KV storage for 67 timing records (200 examples each), including sample SD across seeds (ddof=1) for 14 three-seed non-CODI panels. GPU synchronization and matched execution remain unverified.
- [VERIFIED — DATA CHECK ONLY] Local train, validation and test questions were disjoint within each logic dataset. The strongest tested prompt heuristic scored 52.375% on ProntoQA v2 (n=800) and 66.20% on ProsQA (n=500). ProsQA remains blocked. Passing the tested heuristics cannot exclude other shortcuts.

**Table 1 padding sensitivity control.** On the same first eight nonempty GSM8K test traces at each of four compression factors, changing only padded width at bs=1 changed the decoded prefix in 6/32 comparisons and the step score in 3/32. Trimming the output left the same score differences. Padded single-example token IDs matched the corresponding bs=8 batch in every case. The CPU diagnostic uses frozen tied embeddings, FP16 input compression and FP32 decoding. See the [full reconstruction check](#probe-width-comparison) below.

### M3 checkpoint headers

[VERIFIED — METADATA ONLY] The [header check](scripts/check_replay_metadata.py) found both LoRA matrices for all seven target projections in all 16 layers of each of the 42 non-CODI [replay inputs](configs/replay_metadata.json). The configurations specify rank 128 and alpha 32. The 12 CoT and No-CoT adapters expose saved shapes and configuration. See the [training records](#m3-training-budgets) for their budgets and seeds.

All 30 other configurations match their seed and output path, effective batch 256 and LR 0.0001. GSM8K specifies ten epochs, microbatch 4 and evaluation batch 32. ProntoQA specifies 15 epochs, microbatch 2 and evaluation batch 16. GSM8K Token-MTP seed 0 lacks the dataset field. The [replay loader](scripts/replay_panel.py#L140-L145) requires its specific full-file hash. The nine codec links match their pinned validation gate files. This inspection covers saved metadata only. Full weight integrity, split identity and historical code still need independent checks.

### M3 training budgets

[VERIFIED — METADATA ONLY] All 42 non-CODI runs selected for replay from Tables 7–8 reached their scheduled epochs. The [per-seed record](configs/m3_budgets.json) links 93 training slices to `outputs/<run>/resume_latest.pt`. All 9,750 saved Adam step counters agree within each run. **Describe the comparison as matched epochs within each dataset.**

- **GSM8K** reached 10 epochs and 15,070 nominal updates per run. In 17 of 21 runs, Adam recorded 1–4 fewer steps.
- **ProntoQA v2** reached 15 epochs and 540 nominal updates per run. In 6 of 21 runs, Adam recorded 1–3 fewer steps.

The logs and `metrics.json` identify seeds 0–2 for all 12 CoT and No-CoT runs. They used FP16, microbatch 4 and effective batch 256. Both GSM8K seed 0 files lack a dataset field. Their launch banners and split counts support the assignment.

Four slices reached a time limit. The next slices restored earlier epoch boundaries. The counts exclude discarded work. Eight saved summaries differ from the training output. Their GSM8K, SVAMP, GSM-Hard and MultiArith answer percentages match later evaluations 1106480, 1109078 and 1109079 at printed precision. This check does not validate timing, trace metrics or subsequent regrades.

[UNVERIFIED] Equal optimizer steps and equal token exposure cannot be claimed. The [counter check](docs/codi_protocol.md#m3-training-budgets) cannot identify the cause of each gap, establish historical code identity or confirm scheduler exit status. No answer or timing result changes status.

### Dataset and selection evidence

[VERIFIED — DATA CHECK ONLY] The [offline record](configs/offline_provenance.json) uses zero-based indices. With case folding and whitespace normalization, neither GSM8K-Aug training variant shares a question with validation, official test, SVAMP test, MultiArith test or GSM-Hard. This does not rule out paraphrases or prove historical file identity. The 385,620 training rows contain 385,533 distinct questions. Rows 44,775 and 198,444 assume different wheel counts per bus and give answers 62 and 86. Both training variants preserve answer order. Their questions differ only in whitespace on two rows.

**GSM-Hard overlaps GSM8K test.** Of 1,319 questions in each, 329 match and 328 of those agree on the answer. GSM8K-Aug test row 1309 says 2,280. GSM-Hard row 1318 says 2,180, which matches the sum of 430, 750, 300 and 700. Exchanging the labels changes zero decisions on that item in the six saved GSM8K test and 60 GSM-Hard prediction files in the [prediction register](configs/recorded_predictions.json). Keep both official labels and denominators. The benchmarks share examples and cannot serve as independent replications.

**Logic sources.** The [reproduction](docs/offline_provenance.md) matches all 10,000 ProntoQA v2 rows in split order, including the proof steps and labels. ProsQA matches all three Coconut files byte for byte. Its shortcut failure still blocks reasoning claims.

[VERIFIED — METADATA ONLY] Each of the 42 M3 training chains prints a single test summary after the last validation report. The 30 non-adapter runs log 375 epoch validations. All 255 entries in the 21 available epoch histories agree at printed precision. Eleven runs have an earlier validation score above the final one. The 12 adapter chains print the final save before validation and test. This supports fixed-final reporting. Historical source identity and all selection decisions remain unverified.

**Progression used test results.** The [M2 to M3 wrapper](run_m3_12ep_gated.sbatch#L89-L131) compares Route B with the stronger of fixed CoLaR c=4 and c=5 using GSM8K test summaries. It prints mean-pooled CoLaR + CA separately. Four early launches stopped at +7.96 points against an 8.00-point threshold. The 72 training slices used 7.50 points and printed either +7.96 or +8.21. These are historical launch decisions. Do not describe method selection as validation-only or the margin as a comparison against CoLaR + CA.

### Scoring exclusions

[BLOCKED] **GSM8K step scoring.** At test row 319 the [step parser](dlm/eval/gsm8k_metrics.py#L134-L140) rejects the right side of `<<3/4=3/4>>`. The exact gold trace scores 2/3. The singleton CPU probe returned the exact gold tokens at factors 1, 2 and 3. This affects one of 4,282 test steps and zero of 1,573 validation steps. Preserve recorded values. Regrade affected test traces before citing corrected step scores. Final-answer accuracy uses a separate parser.

[BLOCKED] **Historical logic error labels.** In 18 ProntoQA v2 and 18 ProsQA files, the top-level test error histogram labels every example `malformed_step`, including correct answers. Exclude these histograms from error analysis. The current junk detector flags no gold traces on either test split. Logic ValidStep checks syntax and cannot certify entailment. See [controls and limits](docs/offline_provenance.md#scoring-controls).

### Offline scoring sensitivity

[VERIFIED — CALCULATION ONLY] **GSM8K reconstruction.** Change only the treatment of the fractional gold step at test row 319 in the [CPU comparison](#probe-width-comparison). The saved token hashes identify `3/4` at factors 1, 2 and 3 and `4` at factor 5. Both decoding widths share the same prefix at this row. The mean over 1,301 nonempty traces increases equally at both widths, so the width differences remain unchanged. These are diagnostic lower bounds. They do not replace Table 1, TF or FR scores.

| Factor | Singleton | Padded batch | Change at either width (pp) |
| --- | --- | --- | --- |
| 1 | 95.103% | 97.195% | 0.02562 |
| 2 | 86.474% | 90.726% | 0.02562 |
| 3 | 83.624% | 86.431% | 0.02562 |
| 5 | 71.102% | 75.533% | 0.00000 |

**Logic answer counts.** Subtracting saved correct counts from each full denominator gives 145 incorrect answers over 18 × 800 ProntoQA v2 evaluations and 306 over 18 × 500 ProsQA evaluations. The [per-run counts](configs/score_recovery.json) cover only the affected files. These totals repeat questions across models and seeds. They do not identify error types or independently regrade entire splits.

**Route B seed 0 spot check.** Job 1156580 printed A100 BF16. The first five ProntoQA v2 test records in `outputs/audit_rescores_20261225/prontoqa_v2_sample_proofs.json` match the gold chunks at reconstruction, teacher forcing and free rollout. All five saved answers match gold. The first separator ends each saved rollout after 14, 16, 16, 13, 15 latents respectively. These consecutive examples cannot establish generalization, causal use of the proof or full-split accuracy. See the [offline checks](docs/offline_provenance.md#score-recovery).

### Probe width comparison

[VERIFIED — CALCULATION ONLY] The [CPU comparison](docs/codi_protocol.md#offline-probe-comparison) uses one frozen Table 1 decoder per factor, FP16 compression and FP32 decoding. It scores the same 1,301 nonempty GSM8K test traces in order. Each percentage is mean step exactness across traces. Improved and worsened count traces whose scores changed when decoded in padded batches of eight instead of alone. The last batch has five traces.

| Factor | Unpadded singleton | Padded batch | Batch minus singleton (pp) | Improved | Worsened | Changed prefix |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 95.08% | 97.17% | +2.09 | 37 | 3 | 74 |
| 2 | 86.45% | 90.70% | +4.25 | 75 | 19 | 313 |
| 3 | 83.60% | 86.41% | +2.81 | 64 | 26 | 254 |
| 5 | 71.10% | 75.53% | +4.43 | 100 | 39 | 494 |

Seven of eight reconstruction means agree within 1e-12 when comparing padded batches with the original and singletons with the V100 replay. The only remaining difference (CPU minus recorded) is factor 3 batch -0.01537 pp. Trimming decoded tokens to the true length changed no step scores. The prefix itself can change during decoding. Keep the protocols separate. Original launch settings, teacher-forced and free-running differences remain unresolved. See the [paired summaries and file hashes](configs/probe_evidence.json).

### EOS probe evidence

[VERIFIED — CALCULATION ONLY] All 24 non-CODI EOS summaries in Tables 6–8 for GSM8K and ProntoQA v2 match the printed score lines at their recorded precision. The [producer map](configs/probe_evidence.json) links each seed to its scoring log and the corresponding probe training log. The five schemes have identical reconstruction summaries within each scheme, including M2 reuse of the GSM8K M3 probes. Zero spread here cannot establish independent probe stability. Cache identity at launch, historical batch size, individual generations and the original junk classifications remain unverified.

### Saved panel verification

[POST-PLAN EXTENSION] [VERIFIED — CALCULATION ONLY] The [offline check](scripts/check_saved_panels.py) links the [per-seed producers](configs/saved_panels.json) to the saved files. Original code, weight identity, scheduler exit status and current execution remain unverified.

**Table 8, GSM-Symbolic.** All 105,000 predictions across seven models and three seeds match the question and gold order in `outputs/v100_audit_20261226/data_cache/gsm_symbolic/main/test.jsonl`. Zero-based rows 108 and 119 repeat a question with the same gold. Both count in the 5,000 rows per run (100 templates × 50 instances). The current grader parsed 104,241 answers versus 104,568 originally. No correctness decisions changed. Template, instance and training-seed means and both SD conventions match the saved summaries. This covers the V100 FP16 batch-32 scores only. It excludes in-distribution comparisons and upstream revision identity.

**Table 8e, redundancy.** The 14,871 baseline question hashes match normalized test inputs. Intervention files link by index, gold and baseline prediction and lack independent question hashes. Recomputing time, instance and residual variance from 4,212 six-slot trajectories reproduced all 45 shares across 15 caches. Counts repeat questions across models and seeds. These baselines are separate from Table 8. ProsQA reasoning claims remain [BLOCKED].

**Cache reuse.** Seed 0 caches came from 1145143 and 1145144. The intervention files span 1145198, 1145280 and 1145559. Seeds 1 and 2 reuse caches saved by 1145621 and 1145622 before smoke failures on GSM8K CODI and ProsQA CoLaR + CA respectively. Logs for 1148980 and 1150940 show cache skips followed by passing smoke checks for the included models. CODI is excluded.

### BBH control comparisons

[VERIFIED — CALCULATION ONLY] From the [frozen BBH replay](#frozen-bbh-replay) on CPU FP32. Each difference subtracts the named control from C3a T=1 using unrounded final-state counts over three checkpoints and three evaluation seeds per depth (2,048 examples per batch). The same examples recur across checkpoints. These descriptive percentage-point differences do not establish significance, equal training budgets or a mechanism.

- Depth 4, AR -1.55 pp, Larger head +19.81 pp, Two passes -1.47 pp.
- Depth 8, AR +58.94 pp, Larger head +58.44 pp, Two passes +59.10 pp.

Encoding and decoding the gold answer with the shared autoencoder gives depth 1 6,144/6,144, depth 2 6,144/6,144, depth 4 6,144/6,144, depth 8 6,142/6,144. Each evaluation batch counts once. This checks the final five-object state only.

### Grading saved answers

[VERIFIED — CALCULATION ONLY] Accuracy of the [saved strings](configs/recorded_predictions.json) under the [current grader](scripts/regrade_records.py). The CPU check covers the split, ordered questions and gold labels, parsed counts, correctness and arithmetic. It cannot establish which source generated answers, training fidelity, gate passage or bs=1 equivalence. See the replacement register for scheduled evaluations.

Rows give correct and parsed totals in file order s0, s1, s2. Accuracy includes all n examples per file, counting parse failures as wrong. Three-file means use sample SD across the three labeled seeds (ddof=1). Single-file s0 pilots have no spread. GSM-Hard uses exact Decimal equality. Other splits use the task Decimal tolerance. See [changed decisions](#saved-prediction-checks).

- 1149504, CoT, A100, BF16 from `outputs/cot_rescore_fixed_regex/summary.json`, batch unverified.
- 1160062, No-CoT, V100 FP16 bs=32, `outputs/audit_rescores_v100_20261227/nocot_ood/`.
- 1156580, GSM-Hard, A100 MIG 3g.40gb BF16 bs=32, `outputs/audit_rescores_20261225/gsm_hard/`. Excluded M3 files reused after failed job 1154743. Only directly logged scores qualify.

| Run prefix | Split | Job | n per file | Correct | Parsed | Accuracy (%) |
| --- | --- | --- | --- | --- | --- | --- |
| `m3_cot_10ep` | validation | 1149504 | 500 | 305, 301, 319 | 500, 500, 500 | 61.67 ± 1.89 |
| `m3_cot_10ep` | test | 1149504 | 1319 | 750, 736, 761 | 1319, 1319, 1319 | 56.79 ± 0.95 |
| `m3_cot_10ep` | svamp | 1149504 | 300 | 196, 189, 183 | 300, 300, 300 | 63.11 ± 2.17 |
| `m3_cot_10ep` | multiarith | 1149504 | 180 | 178, 179, 173 | 180, 180, 180 | 98.15 ± 1.79 |
| `m3_nocot_10ep` | svamp | 1160062 | 300 | 126, 131, 134 | 299, 300, 300 | 43.44 ± 1.35 |
| `m3_nocot_10ep` | multiarith | 1160062 | 180 | 108, 103, 100 | 180, 180, 180 | 57.59 ± 2.25 |
| `ta_idtok_colar_c2` | gsm_hard | 1156580 | 1319 | 80, 88, 77 | 1293, 815, 1255 | 6.19 ± 0.43 |
| `full_p2a_colar_c1_c2_cp2` | gsm_hard | 1156580 | 1319 | 92, 90, 93 | 1177, 1060, 1125 | 6.95 ± 0.12 |
| `ta_idtok_colar_c3` | gsm_hard | 1156580 | 1319 | 54, 58, 68 | 888, 1091, 1029 | 4.55 ± 0.55 |
| `full_p2a_colar_c1_c3_cp3` | gsm_hard | 1156580 | 1319 | 58, 63, 58 | 1290, 1304, 1267 | 4.52 ± 0.22 |
| `local_colar_gen_r1` | gsm_hard | 1156580 | 1319 | 143 | 1193 | 10.84 (s0 pilot) |
| `causal_q_colar_gen_r1` | gsm_hard | 1156580 | 1319 | 152 | 1242 | 11.52 (s0 pilot) |
| `m2_colar_7mod_c5` | gsm_hard | 1156580 | 1319 | 72, 69, 78 | 1274, 1301, 1223 | 5.53 ± 0.35 |
| `m2_colar_7mod_c4` | gsm_hard | 1156580 | 1319 | 82, 84, 80 | 1171, 1111, 1151 | 6.22 ± 0.15 |
| `m2_colar_ca_b12_4` | gsm_hard | 1156580 | 1319 | 102, 90, 99 | 1201, 1232, 1257 | 7.35 ± 0.47 |
| `m2_local_colar_gen_r5` | gsm_hard | 1156580 | 1319 | 91 | 1280 | 6.90 (s0 pilot) |
| `m2_res_colar_gen_r5_lam0.02` | gsm_hard | 1156580 | 1319 | 64 | 1263 | 4.85 (s0 pilot) |
| `m2_res_colar_gen_r5_lam0.1` | gsm_hard | 1156580 | 1319 | 70 | 1299 | 5.31 (s0 pilot) |
| `m2_res_colar_gen_r5_lam0.5` | gsm_hard | 1156580 | 1319 | 64 | 1276 | 4.85 (s0 pilot) |
| `m2_compute_aware_gen_b12_4` | gsm_hard | 1156580 | 1319 | 108, 106, 105 | 1313, 1294, 1303 | 8.06 ± 0.12 |
| `colar_surp_aug_step` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 81 | 1304 | 6.14 (s0 pilot) |
| `colar_tail_surp_aug` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 97 | 1249 | 7.35 (s0 pilot) |
| `surprisal_step_aligned_gen` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 103 | 1310 | 7.81 (s0 pilot) |
| `surprisal_unaligned_gen` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 91 | 1101 | 6.90 (s0 pilot) |
| `tail_surp_s2_aug` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 110 | 1298 | 8.34 (s0 pilot) |
| `peak_dual_s2_aug` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 106 | 1301 | 8.04 (s0 pilot) |
| `ca_gen_b8_8` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 108 | 1291 | 8.19 (s0 pilot) |
| `ca_gen_b8_3` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 103 | 1312 | 7.81 (s0 pilot) |
| `ca_gen_b16_5` [POST-PLAN EXTENSION] | gsm_hard | 1156580 | 1319 | 107 | 1289 | 8.11 (s0 pilot) |

### Unified probe replay

[BLOCKED] Table 1 still needs reconciliation. Job 1164634 completed with exit 0:0. The frozen replay used a V100 FP16 backbone, FP32 decoder and bs=1. Each score is mean step exactness over 1,301 nonempty GSM8K traces out of 1,319, with one probe per factor. The reconstruction scores are lower bounds. Each pair shows original → replay. The [CPU width comparison](#probe-width-comparison) quantifies the reconstruction gap and residual differences. The original batch and dtype remain unverified. Teacher-forced and free-running differences still require an independent comparison.

Compare `outputs/track_a_unified_probe/unified_probe_metrics.json` with `outputs/review_frozen_unified/` and the [unrounded rates](configs/unified_replay.json).

| Factor | Review status and scope | Reconstruction | Teacher-forced | Free-running |
| --- | --- | --- | --- | --- |
| 1 | [BLOCKED] · TF and FR unresolved | 97.17% → 95.08% | 82.66% → 81.50% | 46.83% → 45.94% |
| 2 | [BLOCKED] · TF and FR unresolved | 90.70% → 86.45% | 74.83% → 71.75% | 42.17% → 40.41% |
| 3 | [BLOCKED] · TF and FR unresolved | 86.42% → 83.60% | 65.64% → 63.64% | 37.73% → 35.65% |
| 5 | [BLOCKED] · TF and FR unresolved | 75.53% → 71.10% | 51.68% → 49.06% | 32.80% → 31.01% |

### Frozen BBH replay

Table 2 follow-up on CPU FP32 with [weight hashes](configs/bbh_inputs.sha256) and [counts by checkpoint and evaluation seed](configs/bbh_replay.json). Each checkpoint pools three equal batches of 2,048 examples. Values show mean accuracy and population SD (ddof=0) across checkpoints labeled s0, s1 and s2. Depth 8 also lists each checkpoint. A dash means the depth was outside the recorded panel.

| System | Review status and scope | Depth 1 | Depth 2 | Depth 4 | Depth 8 |
| --- | --- | --- | --- | --- | --- |
| AR [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.77 ± 0.23% | 1.95 ± 0.24% (2.23, 1.64, 1.97) |
| Larger head [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | 99.77 ± 0.17% | 99.96 ± 0.03% | 78.41 ± 5.35% | 2.45 ± 0.20% (2.33, 2.73, 2.28) |
| Two passes [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.69 ± 0.21% | 1.78 ± 0.06% (1.79, 1.86, 1.71) |
| C3a T=1 [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | — | — | 98.22 ± 2.49% | 60.89 ± 12.42% (44.21, 64.49, 73.97) |
| C3a T=4 [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | — | — | 99.11 ± 1.22% | 80.52 ± 10.74% (65.74, 84.86, 90.95) |
| C3a T=16 [ARTIFACT] | [VERIFIED — CURRENT] frozen weights only | — | — | 99.14 ± 1.16% | 78.82 ± 10.38% (64.76, 82.19, 89.50) |

Evaluation seeds 12345, 12346 and 12347 restart at each depth. The replay retains compressed correctness masks in `outputs/verification_20261228_1919/bbh/`. Each checkpoint and refinement setting also has a separate bs=1 smoke example, excluded from the rates. Sampling noise and seed order limit comparison to the historical runs. This is an independent evaluation of the saved weights.

**Diagnostic checks.** Table 8d counts changes in correctness, including repeated interventions on one problem. A wrong answer changing to another wrong answer contributes zero flips. The verifier pairs the cached baseline and extracted counterfactual answer at each slot. For Table 8f it recounts local uptake over eligible edits and outcome labels over edits with unique targets. It cannot independently establish the semantic validity of those labels.

## Recorded measurements

**[ARTIFACT] means the recorded measurement was recovered from disk.** The artifact-host verifier rebuilds these tables from the [source manifest](configs/metric_sources.sha256). Historical training revisions and complete launch metadata remain UNVERIFIED unless separately reviewed. [PARTIAL] identifies incomplete evidence. A dash means unavailable or inapplicable.

### Saved prediction checks

The [per-file record](configs/recorded_predictions.json) gives hashes, previous and current counts and zero-based changed indices. The disk check reruns [the grader](scripts/regrade_records.py) on the prediction strings. Counts include repeated questions across seeds and arms. These are CPU rescoring checks of historical generations, before any frozen-weight replay.

| Split | Review status and scope | Files | Records | Decisions changed | Files with changed parse counts | Net parsed change |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k_intervention | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 72 | 94,968 | 52 | — | — |
| gsm_hard | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 60 | 79,140 | 1 | 54 | -861 |
| multiarith | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 6 | 1,080 | 0 | — | — |
| prosqa_intervention | [BLOCKED] shortcut failure | 48 | 24,000 | 0 | — | — |
| svamp | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 6 | 1,800 | 0 | — | — |
| symbolic | [UNVERIFIED — UNSCHEDULED] execution · [inputs and grades checked](#saved-panel-verification) | 21 | 105,000 | 0 | 18 | -327 |
| test | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 6 | 7,914 | 0 | — | — |
| validation | [UNVERIFIED — UNSCHEDULED] execution · decisions recounted | 6 | 3,000 | 0 | — | — |

GSM-Hard uses exact Decimal equality. The optional causal_q s0 prediction at index 461 contains malformed grouping. The current parser gives 152/1,319 correct and 1,242 parsed. The previous values are archived. Other answer panels use the task grader. Only CoT and No-CoT have full saved validation, test, SVAMP and MultiArith checks here.

Offline question and gold order agree for those four splits and GSM-Hard. The [saved panel verification](#saved-panel-verification) checks GSM-Symbolic against the cached split and links Table 8e interventions to question hashes through the separate baselines. Their math parser uses the redundancy script’s numeric extraction and rounding convention, including rejection of malformed final markers. ProsQA uses normalized text matching. A dash indicates no parse-count comparison.

The [replacement register](#active-replacements) covers only the listed measures. A replay checks frozen weights. It cannot recover the historical training code. See the [archived tables and original notes](results_log_archive.md#pre-certification-snapshot-1624a13) for other slices, superseded numbers and prior interpretations. They remain outside current claims.

**Reading Tables 4–8.** Run prefixes expand to seed directories under `outputs/` with suffixes `_s0`, `_s1`, `_s2` in that order. Single-seed rows use s0. Test answer is full-split accuracy. #L is mean latent forward steps. GSM8K-Aug n=1,319, SVAMP n=300, GSM-Hard n=1,319 and MultiArith n=180 including duplicates. GSM-Hard regrades raw predictions behind the summary assembled by 1156580 [ARTIFACT], A100 MIG BF16 batch 32, exact Decimal, `outputs/audit_rescores_20261225/gsm_hard_summary.json`. Parse failures stay in the denominator. Hard parsed and accuracy use the current parser.

TF and FR are step-exact scores. StepFull uses gold steps, ProbAll uses problems and Valid uses predicted steps. Gold and predicted counts are per seed. CoLaR ceilings are EOS probe estimates. Codec ceilings come from the corresponding saved test reconstruction. Per-run metrics, OOD and probe filenames are listed in the manifest. The [extraction code](scripts/result_evidence.py) maps each metric to its source. For M3 Route B on math the listed ceiling is the M2 12/4 codec reference by seed. Exact historical weight lineage remains unverified. Batch, parser or hardware parity across historical evaluations is unverified. Do not use historical math error categories to diagnose logic failures.

### 1. Unified CoLaR probe

**Measurement** · Job 1106523 [ARTIFACT] · V100 · one probe seed. The file `outputs/track_a_unified_probe/unified_probe_metrics.json` covers 1,301 nonempty traces out of 1,319. The execution dtype and batch remain unverified.

**Limits** · Step exactness with gold, teacher-forced (TF) and free-running (FR) latents bounds what this decoder recovered. It cannot establish what the model used to answer.

| Compression | Review status and scope | Reconstruction | TF | FR | FR / reconstruction | Losses in pp, 1−recon / recon−FR |
| --- | --- | --- | --- | --- | --- | --- |
| 1 [ARTIFACT] | [BLOCKED] [TF and FR mismatch](#unified-probe-replay) · [width comparison](#probe-width-comparison) | 97.17% | 82.66% | 46.83% | 0.482 | 2.83 / 50.34 |
| 2 [ARTIFACT] | [BLOCKED] [TF and FR mismatch](#unified-probe-replay) · [width comparison](#probe-width-comparison) | 90.70% | 74.83% | 42.17% | 0.465 | 9.30 / 48.53 |
| 3 [ARTIFACT] | [BLOCKED] [TF and FR mismatch](#unified-probe-replay) · [width comparison](#probe-width-comparison) | 86.42% | 65.64% | 37.73% | 0.437 | 13.58 / 48.69 |
| 5 [ARTIFACT] | [BLOCKED] [TF and FR mismatch](#unified-probe-replay) · [width comparison](#probe-width-comparison) | 75.53% | 51.68% | 32.80% | 0.434 | 24.47 / 42.73 |

### 2. BBH R32K8 mechanism controls

**Measurement** · The saved text reports depth accuracy for 2,048 examples × three eval seeds. Values below use the displayed training-seed percentages (s0, s1, s2), population SD, ddof=0. Rounding can change the last digit. V100 control jobs 1087067 and 1081898 [ARTIFACT]. Original baseline allocation, precision and batch remain unverified.

**Limits** · These synthetic controls test depth sensitivity. They cannot establish transfer to an LLM. The current plan pauses additional synthetic diagnostics.

| System | Review status and scope | Depth 1 | Depth 2 | Depth 4 | Depth 8 |
| --- | --- | --- | --- | --- | --- |
| AR [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.79 ± 0.17% | 2.10 ± 0.55% (2.25, 1.37, 2.69) |
| Larger head [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | 99.82 ± 0.12% | 99.97 ± 0.01% | 78.78 ± 4.73% | 2.62 ± 0.41% (2.08, 2.73, 3.06) |
| Two passes [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.71 ± 0.17% | 1.94 ± 0.24% (1.61, 2.18, 2.03) |
| C3a T=1 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | — | — | 98.18 ± 2.56% (94.56, 99.97, 100.00) | 61.22 ± 12.24% (44.60, 65.32, 73.73) |
| C3a T=4 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | — | — | 99.02 ± 1.34% (97.12, 99.97, 99.97) | 80.83 ± 11.14% (65.62, 84.90, 91.98) |
| C3a T=16 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] original run · [separate CPU replay](#frozen-bbh-replay) | — | — | 99.16 ± 1.15% (97.54, 99.97, 99.97) | 79.02 ± 10.67% (64.58, 82.44, 90.04) |

### 3. Data and LoRA audit

**Measurement** · CPU snapshot in `outputs/track_a_data_audit.json`. The original launch is unverified. Step totals here use the nonempty-step convention.

**Limits** · The file describes counted steps and configured targets. Matching token counts cannot establish identical token sequences or runtime module selection.

A fresh offline CPU recount matched the complete JSON in `outputs/verification_20261228_1919/track_a/outputs/track_a_data_audit.json`. Its LoRA section is a configuration list, independent of weight inspection.

| Split | Review status and scope | Examples | Steps | Steps per example |
| --- | --- | --- | --- | --- |
| train_full [ARTIFACT] | [Reviewed replacement](#claim-ledger) step recount | 385,620 | 1,001,846 | 2.60 |
| train_5000 [ARTIFACT] | [Reviewed replacement](#claim-ledger) step recount | 5,000 | 12,968 | 2.59 |
| validation [ARTIFACT] | [Reviewed replacement](#claim-ledger) step recount | 500 | 1,573 | 3.15 |
| test [ARTIFACT] | [Reviewed replacement](#claim-ledger) step recount | 1,319 | 4,282 | 3.25 |

| Test chunking | Review status and scope | CoLaR chunks | C1 chunks | Mean tokens, CoLaR / C1 | Exact token match |
| --- | --- | --- | --- | --- | --- |
| c2_cp2 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] recount matched | 12.69 | 13.97 | 24.93 / 24.93 | 6.29% |
| c3_cp3 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] recount matched | 8.63 | 9.97 | 24.93 / 24.93 | 6.29% |
| c5_cp6 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] recount matched | 5.39 | 6.47 | 24.93 / 24.93 | 6.29% |

| Phase | Review status and scope | Targets | Rank / alpha |
| --- | --- | --- | --- |
| phase1a_cot_nocot [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] configured targets only | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | 128 / 32 |
| phase1b_codec_and_gen [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] configured targets only | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | 128 / 32 |
| phase2a_colar_and_variants [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] configured targets only | q_proj, v_proj | 128 / 32 |
| phase2c_token_mtp [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] configured targets only | q_proj, v_proj | 128 / 32 |
| m1_codec_colar_gen [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] configured targets only | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj | 128 / 32 |

### 4. C1 identical-token control

**Measurement** · Three training seeds, population SD (ddof=0). Job 1087305 [ARTIFACT] covers the identical-token sweep. Use the per-run GSM8K and OOD files plus the Decimal rescore. Original batch and precision parity remain unverified.

**Limits** · Compare each identical-token baseline to its corresponding C1 run. The small differences do not establish an advantage across training seeds.

| Run prefix | Review status and scope | Test answer (seed order) | #L | SVAMP | GSM-Hard | Hard parsed | MultiArith |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ta_idtok_colar_c2` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164637, 1164638, 1164639<br>[Saved grades only](#grading-saved-answers) | 27.27 ± 0.66% (26.84, 28.20, 26.76) | 12.53 ± 0.67 | 44.78 ± 1.55% | 6.19 ± 0.35% | 1293/815/1255 | 91.11 ± 1.64% |
| `full_p2a_colar_c1_c2_cp2` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164637, 1164638, 1164639<br>[Saved grades only](#grading-saved-answers) | 28.61 ± 0.66% (29.49, 28.43, 27.90) | 13.23 ± 0.33 | 47.78 ± 0.63% | 6.95 ± 0.09% | 1177/1060/1125 | 92.96 ± 1.46% |
| `ta_idtok_colar_c3` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164637, 1164638, 1164639<br>[Saved grades only](#grading-saved-answers) | 19.23 ± 0.31% (19.48, 18.80, 19.41) | 9.26 ± 0.43 | 35.78 ± 0.42% | 4.55 ± 0.45% | 888/1091/1029 | 79.07 ± 1.39% |
| `full_p2a_colar_c1_c3_cp3` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164637, 1164638, 1164639<br>[Saved grades only](#grading-saved-answers) | 19.61 ± 1.02% (20.85, 19.64, 18.35) | 9.42 ± 0.33 | 35.89 ± 2.11% | 4.52 ± 0.18% | 1290/1304/1267 | 73.52 ± 1.14% |

### 5. M1 and M2 codec gates

**Measurement** · Each row uses `codec_metrics.json` under its output directory. Dev n=500, test n=1,319. Gate on dev step exactness ≥95%. The local R=1 log (1087062 [ARTIFACT], A100 BF16, training batch 256) agrees with the JSON. The optional causal_q codec ran under 1090178 [ARTIFACT].

**Limits** · Answer recovery uses reconstructed gold traces. Separate step scores decide whether generator training is allowed. A failed gate blocks progression even when answer recovery is high. No PAD-sliced replacement is assumed.

| Codec | Review status and scope | Dev answer | Test answer | Dev step | Test step | Recorded gate |
| --- | --- | --- | --- | --- | --- | --- |
| `local_codec_r1_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164635 | 85.00% | 84.15% | 99.85% | 99.95% | PASS |
| `causal_q_codec_r1_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164635 | 100.00% | 100.00% | 100.00% | 99.97% | PASS |
| `local_codec_r5_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164636 | 99.60% | 99.17% | 99.83% | 99.66% | PASS |
| `m2_res_colar_r5_lam0.02_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164636 | 93.00% | 91.51% | 99.90% | 99.92% | PASS |
| `m2_res_colar_r5_lam0.1_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164636 | 93.00% | 91.43% | 99.87% | 99.89% | PASS |
| `m2_res_colar_r5_lam0.5_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164636 | 93.20% | 91.43% | 99.64% | 99.54% | PASS |
| `m2_compute_aware_b12_4_s0` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164640 | 93.20% | 91.43% | 100.00% | 99.87% | PASS |
| `m2_compute_aware_b12_4_s1` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164641 | 93.20% | 91.51% | 100.00% | 99.80% | PASS |
| `m2_compute_aware_b12_4_s2` [ARTIFACT] | ceilings [REPLACEMENT QUEUED] 1164642 | 93.20% | 91.51% | 100.00% | 99.88% | PASS |
| `surprisal_step_aligned_codec_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.20% | 91.51% | 100.00% | 99.85% | PASS |
| `surprisal_unaligned_codec_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 92.80% | 91.43% | 99.87% | 99.87% | PASS |
| `surprisal_nl_step_aligned_codec_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [BLOCKED] dev gate failed | 97.00% | 96.66% | 89.31% | 89.70% | **FAIL · BLOCKED** |
| `tail_surp_s1_aug_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.20% | 91.51% | 99.83% | 99.71% | PASS |
| `tail_surp_s1_nl_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [BLOCKED] dev gate failed | 97.00% | 96.66% | 77.18% | 76.62% | **FAIL · BLOCKED** |
| `peak_dual_s1_aug_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.00% | 91.51% | 99.76% | 99.85% | PASS |
| `peak_dual_s1_nl_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [BLOCKED] dev gate failed | 97.20% | 96.89% | 53.39% | 54.48% | **FAIL · BLOCKED** |
| `nl_clause_pd_s1_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [BLOCKED] dev gate failed | 96.80% | 95.68% | 54.72% | 52.19% | **FAIL · BLOCKED** |
| `ca_codec_b8_8_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.20% | 91.58% | 100.00% | 99.97% | PASS |
| `ca_codec_b8_3_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.20% | 91.58% | 100.00% | 99.97% | PASS |
| `ca_codec_b16_5_s0` [ARTIFACT] [POST-PLAN EXTENSION] | [UNVERIFIED — UNSCHEDULED] diagnostic | 93.20% | 91.58% | 99.96% | 99.81% | PASS |

**Flow pilots** · One seed. Phase 1b survives as `outputs/phase1b_gen_r1_s0.txt` only. The local pilot trained in 1087304 [ARTIFACT]. The displayed re-evaluation is from 1109114 [ARTIFACT]. Its 3x result differs from the training log.

| Generator | Review status and scope | Test answer | Test ceiling | TF | FR | Latent steps |
| --- | --- | --- | --- | --- | --- | --- |
| Phase 1b [PARTIAL] | [UNVERIFIED — UNSCHEDULED] flow pilot | 4.70% | — | 58.35% | 14.66% | — |
| Local Flow-AR 1x [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] flow pilot | 2.58% | 99.95% | 36.01% | 8.04% | 52.84 |
| Local Flow-AR 3x [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] flow pilot | 8.87% | 99.95% | 64.05% | 22.04% | 52.84 |

**M1 CoLaR generators** · One seed, final dev answers from the epoch-three logs 1087063 and 1090179 [ARTIFACT]. The causal_q comparison is optional in the plan. Test results use BF16 refresh 1109036 [ARTIFACT]. Historical question truncation limits the comparison.

| Run prefix | Review status and scope | Final dev | Test answer (seed order) | #L | SVAMP | GSM-Hard | Hard parsed | MultiArith |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `local_colar_gen_r1` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164635<br>[Saved grades only](#grading-saved-answers) | 53.60% | 47.16% | 25.07 | 61.33% | 10.84% | 1193 | 95.56% |
| `causal_q_colar_gen_r1` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164635<br>[Saved grades only](#grading-saved-answers) | 53.60% | 48.07% | 25.94 | 59.00% | 11.52% | 1242 | 96.11% |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `local_colar_gen_r1` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164635 | 99.95% | 85.48% | 49.82% | 34.91% | 19.86% | 80.85% | 4282 | 4130 |
| `causal_q_colar_gen_r1` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164635 | 99.97% | 88.69% | 51.14% | 35.38% | 19.41% | 82.13% | 4282 | 4293 |

### 6. M2 matched latent budget

**Measurement** · Three training seeds with sample SD (ddof=1) for CoLaR and Compute-Aware Codec-Gen. The remaining rows are single-seed pilots. Generator jobs 1095065, 1099048, 1099050, 1099051, 1099049, 1104546, 1099377, 1095049, 1095876, 1095877, 1095013, 1095050, 1095040 and 1095048 [ARTIFACT]. EOS probe job 1160061 [ARTIFACT] used a V100 FP16 backbone with an FP32 probe. Timing uses 200 examples per available seed from efficiency_bs1, except c=5 from efficiency_gsm8k. Historical batch sizes and devices varied. Only recorded final validation results are shown.

**Limits** · Compare three-epoch answer quality, latent count and step recovery. Similar latent counts do not establish matched wall time. [UNVERIFIED] Three-epoch faithful CODI has no scheduled replacement.

| Run prefix | Review status and scope | Final dev | Test answer (seed order) | #L | SVAMP | GSM-Hard | Hard parsed | MultiArith | ms/ex | KV KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m2_colar_7mod_c5` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164640, 1164641, 1164642<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 28.67 ± 0.58% | 25.57 ± 0.24% (25.40, 25.47, 25.85) | 5.80 ± 0.25 | 46.00 ± 0.88% | 5.53 ± 0.35% | 1274/1301/1223 | 83.15 ± 1.16% | 303.71 ± 1.20 | 2602.77 ± 6.18 |
| `m2_colar_7mod_c4` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164640, 1164641, 1164642<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 30.80 ± 1.31% | 27.65 ± 0.43% (27.29, 28.13, 27.52) | 7.16 ± 0.29 | 47.44 ± 2.78% | 6.22 ± 0.15% | 1171/1111/1151 | 90.93 ± 1.40% | 336.47 ± 6.92 | 2648.91 ± 9.36 |
| `m2_colar_ca_b12_4` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164640, 1164641, 1164642<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 39.07 ± 0.61% | 33.41 ± 1.31% (33.97, 31.92, 34.34) | 6.18 ± 0.07 | 53.78 ± 2.69% | 7.35 ± 0.47% | 1201/1232/1257 | 92.41 ± 1.16% | 307.93 ± 3.29 | 2615.41 ± 2.74 |
| `m2_local_colar_gen_r5` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164636<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 32.40% | 29.04% | 5.69 | 47.67% | 6.90% | 1280 | 87.22% | 308.52 | 2603.84 |
| `m2_res_colar_gen_r5_lam0.02` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164636<br>[Saved grades only](#grading-saved-answers) | 25.60% | 23.43% | 5.60 | 40.00% | 4.85% | 1263 | 80.56% | — | — |
| `m2_res_colar_gen_r5_lam0.1` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164636<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 24.20% | 24.41% | 5.66 | 40.00% | 5.31% | 1299 | 81.67% | 308.14 | 2602.24 |
| `m2_res_colar_gen_r5_lam0.5` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164636<br>[Saved grades only](#grading-saved-answers) | 25.40% | 23.05% | 5.63 | 41.00% | 4.85% | 1276 | 83.33% | — | — |
| `m2_compute_aware_gen_b12_4` [ARTIFACT] | answers, #L and parse counts [REPLACEMENT QUEUED] 1164640, 1164641, 1164642<br>[UNVERIFIED — UNSCHEDULED] timing and KV<br>[Saved grades only](#grading-saved-answers) | 42.27 ± 0.31% | 35.86 ± 0.46% (36.16, 35.33, 36.09) | 6.45 ± 0.10 | 53.89 ± 2.17% | 8.06 ± 0.12% | 1313/1294/1303 | 92.41 ± 0.32% | 314.25 ± 8.48 | 2624.59 ± 0.51 |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m2_colar_7mod_c5` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 87.21 ± 0.00% | 54.97 ± 0.98% | 33.39 ± 0.43% | 13.50 ± 0.38% | 3.31 ± 0.24% | 30.95 ± 0.17% | 4282/4282/4282 | 3739/3835/3881 |
| `m2_colar_7mod_c4` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 92.08 ± 0.00% | 65.50 ± 0.43% | 36.42 ± 0.45% | 13.90 ± 0.43% | 3.41 ± 0.33% | 28.93 ± 0.98% | 4282/4282/4282 | 4124/4269/4152 |
| `m2_colar_ca_b12_4` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 90.03 ± 0.00% | 79.12 ± 0.98% | 39.06 ± 0.45% | 14.57 ± 0.22% | 1.90 ± 0.15% | 32.64 ± 0.59% | 4282/4282/4282 | 4245/4285/4335 |
| `m2_local_colar_gen_r5` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164636 | 99.66% | 58.34% | 35.49% | 20.83% | 7.13% | 45.53% | 4282 | 3679 |
| `m2_res_colar_gen_r5_lam0.02` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164636 | 99.92% | 57.06% | 33.68% | 12.31% | 3.79% | 26.05% | 4282 | 3981 |
| `m2_res_colar_gen_r5_lam0.1` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164636 | 99.89% | 56.85% | 32.25% | 12.63% | 3.79% | 27.06% | 4282 | 4002 |
| `m2_res_colar_gen_r5_lam0.5` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164636 | 99.54% | 53.05% | 29.98% | 9.39% | 2.35% | 22.89% | 4282 | 3989 |
| `m2_compute_aware_gen_b12_4` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1164640, 1164641, 1164642 | 99.85 ± 0.04% | 88.00 ± 0.98% | 43.79 ± 0.53% | 27.95 ± 0.65% | 13.62 ± 0.52% | 58.51 ± 1.14% | 4282/4282/4282 | 4181/4114/4190 |

**[POST-PLAN EXTENSION]** · Single-seed chunking and budget pilots. Jobs 1121101, 1122503, 1120747, 1120748, 1122500, 1122643 and 1122843 [ARTIFACT]. Earlier non-EOS probes are excluded.

| Run prefix | Review status and scope | Final dev | Test answer (seed order) | #L | SVAMP | GSM-Hard | Hard parsed | MultiArith | ms/ex | KV KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `colar_surp_aug_step` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 28.20% | 26.61% | 6.24 | 38.33% | 6.14% | 1304 | 78.33% | 308.64 | 2619.68 |
| `colar_tail_surp_aug` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 37.20% | 32.83% | 5.96 | 52.67% | 7.35% | 1249 | 92.22% | 309.22 | 2609.76 |
| `surprisal_step_aligned_gen` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 36.80% | 31.39% | 6.38 | 46.00% | 7.81% | 1310 | 81.11% | 319.42 | 2626.88 |
| `surprisal_unaligned_gen` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 34.20% | 28.13% | 6.83 | 43.00% | 6.90% | 1101 | 84.44% | 332.63 | 2644.32 |
| `tail_surp_s2_aug` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 43.20% | 35.56% | 6.40 | 57.00% | 8.34% | 1298 | 92.22% | 347.16 | 2619.68 |
| `peak_dual_s2_aug` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 39.60% | 33.89% | 6.36 | 55.33% | 8.04% | 1301 | 93.89% | 420.76 | 2621.28 |
| `ca_gen_b8_8` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 41.40% | 34.50% | 6.60 | 54.67% | 8.19% | 1291 | 92.22% | 275.39 | 2629.12 |
| `ca_gen_b8_3` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 43.80% | 35.56% | 6.77 | 55.00% | 7.81% | 1312 | 91.11% | 275.91 | 2633.76 |
| `ca_gen_b16_5` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic<br>[Saved grades only](#grading-saved-answers) | 40.00% | 34.65% | 6.45 | 55.00% | 8.11% | 1289 | 91.67% | 268.56 | 2621.28 |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `surprisal_step_aligned_gen` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.85% | 57.36% | 38.76% | 24.03% | 10.39% | 54.68% | 4282 | 3822 |
| `surprisal_unaligned_gen` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.87% | 51.19% | 37.01% | 22.58% | 10.16% | 47.75% | 4282 | 3864 |
| `tail_surp_s2_aug` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.71% | 79.27% | 41.59% | 26.65% | 12.21% | 55.62% | 4282 | 4178 |
| `peak_dual_s2_aug` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.85% | 66.73% | 38.53% | 23.94% | 11.07% | 55.64% | 4282 | 3988 |
| `ca_gen_b8_8` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.97% | 87.57% | 42.89% | 27.25% | 13.65% | 55.80% | 4282 | 4269 |
| `ca_gen_b8_3` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.97% | 86.64% | 43.33% | 28.00% | 13.72% | 58.67% | 4282 | 4128 |
| `ca_gen_b16_5` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 99.81% | 86.22% | 42.50% | 27.14% | 13.65% | 56.92% | 4282 | 4148 |

### 7. M3 logic

**Measurement** · Three training seeds, sample SD (ddof=1). ProntoQA v2 uses 800 examples. ProsQA uses 500. V100 EOS probe jobs 1157557 and 1159954 [ARTIFACT] cover ProntoQA. ProsQA timing uses A100 BF16 bs=1, n=200, job 1139447 [ARTIFACT].

**Limits** · The shortcut screen only covers tested heuristics. Hold ProsQA comparisons. ProntoQA answers and timing have replacements. Neither task has corrected CODI training queued.

[UNVERIFIED — UNSCHEDULED] **prontoqa_v2** · Best prompt-only heuristic 52.38% on 800 test items. PASS.

| Run prefix | Review status and scope | Test answer (seed order) | #L | ms/ex | KV KB |
| --- | --- | --- | --- | --- | --- |
| `m3_prontoqa_v2_cot_15ep` [ARTIFACT] · [replay](#active-replacements) | test [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.79 ± 0.07% (99.75, 99.88, 99.75) | — | — | — |
| `m3_prontoqa_v2_nocot_15ep` [ARTIFACT] · [replay](#active-replacements) | test [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 95.96 ± 1.13% (95.12, 97.25, 95.50) | — | — | — |
| `m3_prontoqa_v2_mtp_c5_15ep` [ARTIFACT] · [replay](#active-replacements) | test and #L [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.79 ± 0.07% (99.88, 99.75, 99.75) | 17.17 ± 0.01 | — | — |
| `m3_prontoqa_v2_colar7_15ep` [ARTIFACT] · [replay](#active-replacements) | test and #L [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.58 ± 0.26% (99.38, 99.88, 99.50) | 17.03 ± 0.06 | — | — |
| `m3_prontoqa_v2_colar_ca_b12_4_15ep` [ARTIFACT] · [replay](#active-replacements) | test and #L [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.08 ± 0.69% (99.12, 98.38, 99.75) | 14.51 ± 0.04 | — | — |
| `m3_prontoqa_v2_rap_gen_15ep` [ARTIFACT] · [replay](#active-replacements) | test and #L [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.67 ± 0.19% (99.50, 99.88, 99.62) | 16.54 ± 0.01 | — | — |
| `m3_prontoqa_v2_rb_gen_15ep` [ARTIFACT] · [replay](#active-replacements) | test and #L [REPLACEMENT QUEUED] 1163743, 1163744, 1163745<br>timing and KV [REPLACEMENT QUEUED] 1163747 | 99.88 ± 0.00% (99.88, 99.88, 99.88) | 14.54 ± 0.00 | — | — |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m3_prontoqa_v2_colar7_15ep` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 97.61 ± 0.00% | 96.21 ± 0.84% | 81.94 ± 4.44% | 81.94 ± 4.44% | 36.75 ± 5.29% | 97.26 ± 0.13% | 8800/8800/8800 | 8537/8659/8633 |
| `m3_prontoqa_v2_colar_ca_b12_4_15ep` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 94.94 ± 0.00% | 90.17 ± 3.37% | 84.91 ± 4.02% | 84.91 ± 4.02% | 41.04 ± 13.27% | 97.01 ± 1.23% | 8800/8800/8800 | 8714/8689/8638 |
| `m3_prontoqa_v2_rap_gen_15ep` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1163743, 1163744, 1163745 | 100.00 ± 0.00% | 99.72 ± 0.06% | 98.89 ± 0.27% | 98.89 ± 0.27% | 92.83 ± 0.64% | 99.89 ± 0.05% | 8800/8800/8800 | 8796/8797/8793 |
| `m3_prontoqa_v2_rb_gen_15ep` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1163743, 1163744, 1163745 | 100.00 ± 0.00% | 99.78 ± 0.14% | 99.55 ± 0.16% | 99.55 ± 0.16% | 97.75 ± 0.98% | 99.99 ± 0.01% | 8800/8800/8800 | 8800/8801/8798 |

[BLOCKED] **prosqa** · Best prompt-only heuristic 66.20% on 500 test items. **FAIL · diagnostic only**.

| Run prefix | Review status and scope | Test answer (seed order) | #L | ms/ex | KV KB |
| --- | --- | --- | --- | --- | --- |
| `m3_prosqa_cot_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 96.53 ± 0.61% (97.20, 96.40, 96.00) | — | 1023.75 ± 31.76 | 11880.96 ± 37.00 |
| `m3_prosqa_nocot_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 99.87 ± 0.12% (100.00, 99.80, 99.80) | — | 183.32 ± 0.42 | 10719.04 ± 0.00 |
| `m3_prosqa_mtp_c5_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 96.27 ± 1.22% (95.20, 96.00, 97.60) | 8.33 ± 0.40 | 433.60 ± 2.76 | 12120.00 ± 17.08 |
| `m3_prosqa_colar7_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 94.27 ± 1.29% (92.80, 94.80, 95.20) | 7.46 ± 0.18 | 390.28 ± 9.85 | 11104.80 ± 12.24 |
| `m3_prosqa_colar_ca_b12_4_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 95.60 ± 1.06% (94.80, 96.80, 95.20) | 8.71 ± 0.25 | 446.57 ± 26.20 | 11162.40 ± 29.66 |
| `m3_prosqa_rap_gen_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 97.00 ± 1.11% (95.80, 98.00, 97.20) | 7.35 ± 0.21 | 403.15 ± 9.35 | 11103.36 ± 10.43 |
| `m3_prosqa_rb_gen_15ep` [ARTIFACT] · HOLD | [BLOCKED] shortcut failure | 96.60 ± 1.06% (97.00, 95.40, 97.40) | 8.09 ± 0.35 | 414.22 ± 16.72 | 11119.95 ± 19.99 |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m3_prosqa_colar7_15ep` [ARTIFACT] | [BLOCKED] shortcut failure | 95.86 ± 0.00% | 87.13 ± 0.26% | 61.14 ± 1.55% | 60.00 ± 1.82% | 34.47 ± 1.21% | 91.40 ± 0.59% | 1891/1891/1891 | 2160/2173/2198 |
| `m3_prosqa_colar_ca_b12_4_15ep` [ARTIFACT] | [BLOCKED] shortcut failure | 98.18 ± 0.02% | 84.33 ± 0.34% | 67.69 ± 1.28% | 66.84 ± 1.18% | 28.00 ± 0.40% | 97.22 ± 0.15% | 1891/1891/1891 | 2179/2170/2173 |
| `m3_prosqa_rap_gen_15ep` [ARTIFACT] | [BLOCKED] shortcut failure | 100.00 ± 0.00% | 87.89 ± 0.36% | 70.51 ± 0.37% | 70.23 ± 0.42% | 58.87 ± 1.33% | 99.60 ± 0.19% | 1891/1891/1891 | 1971/2083/1987 |
| `m3_prosqa_rb_gen_15ep` [ARTIFACT] | [BLOCKED] shortcut failure | 100.00 ± 0.00% | 89.03 ± 0.85% | 72.85 ± 0.56% | 72.22 ± 0.34% | 63.07 ± 0.83% | 99.68 ± 0.21% | 1891/1891/1891 | 2079/1915/2069 |

### 8. M3 GSM8K-Aug

**Measurement** · Three training seeds, sample SD (ddof=1). Fixed-regex CoT from 1149504 [ARTIFACT], No-CoT SVAMP and MultiArith from 1160062 [ARTIFACT] on V100 FP16. A100 BF16 bs=1 timing uses 200 examples (1139440 [ARTIFACT]). EOS probes use 1157556, 1159955, 1159956 and 1159957 [ARTIFACT].

**Limits** · CoT scored above Compute-Aware Codec-Gen on the saved test evaluations. Batch and grader differences limit close comparisons. Corrected CODI is [pending review](#active-replacements). No legacy CODI seed contributes to these means.

**[PARTIAL] Reused files.** Job 1154743 failed during ProntoQA proof formatting after saving No-CoT ID and M3 GSM-Hard results. The successful follow-up reused them. The [replacement jobs](#active-replacements) cover these cells. Do not cite them as fresh runs.

| Run prefix | Review status and scope | Test answer (seed order) | #L | SVAMP | GSM-Hard | Hard parsed | MultiArith | GSM-Symbolic¹ | ms/ex | KV KB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m3_cot_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts [REPLACEMENT QUEUED] 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification)<br>[Saved grades only](#grading-saved-answers) | 56.79 ± 0.95% (56.86, 55.80, 57.70) | — | 63.11 ± 2.17% | 14.35 ± 0.09% [PARTIAL] | 1318/1316/1316 | 98.15 ± 1.79% | 45.77 ± 2.33% | 695.77 ± 10.72 | 2987.52 ± 13.47 |
| `m3_nocot_10ep` [PARTIAL] · [replay](#active-replacements) | test, OOD and parse counts [REPLACEMENT QUEUED] 1163023, 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification)<br>[Saved grades only](#grading-saved-answers) | 28.05 ± 0.27% (27.98, 27.82, 28.35) | — | 43.44 ± 1.35% | 6.37 ± 0.67% [PARTIAL] | 1310/1310/1314 | 57.59 ± 2.25% | 12.70 ± 0.46% | 102.80 ± 1.80 | 2176.21 ± 2.06 |
| `m3_mtp_c5_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts and #L [REPLACEMENT QUEUED] 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification) | 40.66 ± 0.80% (40.79, 39.80, 41.39) | 5.68 ± 0.06 | 56.56 ± 1.84% | 9.45 ± 0.56% [PARTIAL] | 1304/1298/1306 | 93.33 ± 2.55% | 27.56 ± 0.61% | 245.06 ± 3.56 | 3226.40 ± 9.31 |
| `m3_colar7_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts and #L [REPLACEMENT QUEUED] 1163023, 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification) | 33.74 ± 0.50% (34.27, 33.66, 33.28) | 5.75 ± 0.23 | 51.44 ± 0.51% | 7.73 ± 0.27% [PARTIAL] | 1214/1282/1195 | 86.67 ± 3.09% | 17.27 ± 1.05% | 256.91 ± 4.15 | 2602.56 ± 4.56 |
| `m3_colar_ca_b12_4_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts and #L [REPLACEMENT QUEUED] 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification) | 39.93 ± 0.31% (40.26, 39.65, 39.88) | 6.32 ± 0.05 | 54.56 ± 1.64% | 8.90 ± 0.29% [PARTIAL] | 1193/1224/1180 | 94.26 ± 2.63% | 24.87 ± 0.76% | 256.67 ± 3.33 | 2621.12 ± 2.96 |
| `m3_colar7_c4_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts and #L [REPLACEMENT QUEUED] 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification) | 35.10 ± 0.72% (34.27, 35.56, 35.48) | 6.77 ± 0.06 | 53.00 ± 2.85% | 8.29 ± 0.23% [PARTIAL] | 1125/1132/1196 | 94.81 ± 1.79% | 21.63 ± 1.35% | 271.69 ± 6.02 | 2638.40 ± 4.90 |
| `m3_route_b_10ep` [ARTIFACT] · [replay](#active-replacements) | test, OOD and parse counts and #L [REPLACEMENT QUEUED] 1163023, 1163740, 1163741, 1163742<br>timing and KV [REPLACEMENT QUEUED] 1163746<br>[UNVERIFIED — UNSCHEDULED] GSM-Symbolic execution · [grades checked](#saved-panel-verification) | 42.00 ± 0.77% (41.85, 41.32, 42.84) | 6.48 ± 0.03 | 55.89 ± 3.60% | 9.63 ± 0.39% [PARTIAL] | 1315/1304/1307 | 97.04 ± 0.85% | 27.65 ± 0.80% | 267.42 ± 1.82 | 2626.72 ± 2.26 |

| Run prefix | Review status and scope | Test ceiling | TF | FR | StepFull | ProbAll | Valid | Gold steps | Predicted steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `m3_colar7_10ep` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 87.21 ± 0.00% | 60.16 ± 0.71% | 38.47 ± 0.52% | 17.69 ± 0.41% | 5.10 ± 0.74% | 37.79 ± 0.03% | 4282/4282/4282 | 3983/4014/3909 |
| `m3_colar_ca_b12_4_10ep` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 90.03 ± 0.00% | 80.68 ± 0.98% | 43.76 ± 0.24% | 17.72 ± 0.88% | 2.40 ± 0.34% | 39.01 ± 1.01% | 4282/4282/4282 | 4243/4322/4314 |
| `m3_colar7_c4_10ep` [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] EOS execution · [score logs checked](#eos-probe-evidence) | 92.08 ± 0.00% | 69.27 ± 0.34% | 40.98 ± 0.84% | 18.00 ± 0.68% | 5.26 ± 0.32% | 38.83 ± 0.33% | 4282/4282/4282 | 4198/4161/4161 |
| `m3_route_b_10ep` [ARTIFACT] | codec traces [REPLACEMENT QUEUED] 1163741, 1163742<br>[UNVERIFIED — UNSCHEDULED] seed 0 traces | 99.85 ± 0.04% | 89.53 ± 0.36% | 46.05 ± 0.32% | 31.25 ± 0.37% | 17.16 ± 0.57% | 69.96 ± 0.38% | 4282/4282/4282 | 4212/4191/4189 |

¹ [POST-PLAN EXTENSION] GSM-Symbolic accuracy over 5,000 items per seed from `outputs/gsm_symbolic_eval/gsm_symbolic_merged_m3_sched.json`. Jobs 1160257, 1160258, 1160259 and 1160260 [ARTIFACT]. Excluded from replacement coverage.

### 8a. Gatekeeper [POST-PLAN EXTENSION]

**Measurement** · Route B s0, GSM8K, V100 FP16. Source `outputs/m3_route_b_10ep_s0_gatekeeper_diag.json`. Batch and launch ID unverified.

**Limits** · Token-exact chunk recovery conditions on availability or a clean prefix. The conditional rates cannot be read as full-trace accuracy.

| Chunk | Review status and scope | Gold | Ceiling | TF | FR present (n) | FR clean prefix (n) |
| --- | --- | --- | --- | --- | --- | --- |
| expr [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 4291 | 99.39% | 47.45% | 35.77% (3908) | 52.24% (2121) |
| res [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 4285 | 99.98% | 93.68% | 46.62% (3891) | 95.85% (1109) |

### 8b. Error overlap [POST-PLAN EXTENSION]

**Measurement** · Job 1115846 [ARTIFACT], BF16, `outputs/pre_arch_diagnostics.json`, three Route B seeds over the same 1,319 problems.

**Limits** · Each example contributes once to a seed pair. Pair agreement cannot establish independence.

| Pair A/B | Review status and scope | Both correct | Only A wrong | Only B wrong | Both wrong |
| --- | --- | --- | --- | --- | --- |
| s0_vs_s1 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 441 | 105 | 110 | 663 |
| s0_vs_s2 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 437 | 126 | 114 | 642 |
| s1_vs_s2 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic | 435 | 128 | 111 | 645 |

### 8c. Paired fallback [POST-PLAN EXTENSION]

**Measurement** · Job 1149504 [ARTIFACT], A100 BF16. Use `outputs/cot_verified_flagged_split_fixed_regex.json` and the all-valid threshold.

**Limits** · This pairs Route B and CoT by training seed. The check uses extracted Route B answers and raw CoT text. Coverage alone cannot predict the accuracy or latency of switching to CoT for flagged answers.

| Seed | Review status and scope | Accepted | Flagged | Empirical cascade | CoT |
| --- | --- | --- | --- | --- | --- |
| s0 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 621 | 698 | 54.13% | 56.86% |
| s1 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 589 | 730 | 55.57% | 55.80% |
| s2 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 634 | 685 | 55.04% | 57.70% |

### 8d. Single-slot causal interventions [POST-PLAN EXTENSION]

**Measurement** · A100 BF16 s0. GSM8K jobs 1151223, 1144342, 1145123 and 1145124 [ARTIFACT]. Source `outputs/causal_audit/summary.json`. CODI omitted.

**Limits** · Flip rates count interventions, including repeat interventions on one problem. A changed answer alone cannot show faithful reasoning.

| Model | Review status and scope | Intervention | n | Flip | Right to wrong | Wrong to right |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k_cot [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | mean_step | 4324 | 36.26% | 33.44% | 2.82% |
| gsm8k_cot [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | zero | 4324 | 22.11% | 18.55% | 3.56% |
| gsm8k_route_b [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | mean_step | 8532 | 36.17% | 34.92% | 1.25% |
| gsm8k_route_b [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | zero | 8532 | 33.73% | 32.28% | 1.45% |
| gsm8k_colar_ca [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | mean_step | 8300 | 34.83% | 33.60% | 1.23% |
| gsm8k_colar_ca [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | zero | 8300 | 25.58% | 23.52% | 2.06% |
| gsm8k_colar_c5 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | mean_step | 7585 | 27.01% | 26.12% | 0.90% |
| gsm8k_colar_c5 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | zero | 7585 | 21.69% | 19.35% | 2.33% |

### 8e. Multi-slot redundancy [POST-PLAN EXTENSION]

**Measurement** · A100 BF16 bs=1. Variance jobs 1145187, 1148980 and 1150940 [ARTIFACT]. See [cache and intervention provenance](#saved-panel-verification). Three training seeds, sample SD (ddof=1). Inputs under `outputs/causal_audit/redundancy_step2/` use var_decomp and all_slot.

**Limits** · Variance shares use the balanced six-slot subset. Interventions use the full split (GSM8K 1,319 or ProsQA 500). The ProsQA shortcut caveat applies throughout.

| Model | Review status and scope | n by seed | Time | Instance | Residual |
| --- | --- | --- | --- | --- | --- |
| gsm8k_route_b [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] execution · [tensor shares checked](#saved-panel-verification) | 419/420/382 | 16.87 ± 2.84% | 25.01 ± 0.66% | 58.11 ± 2.22% |
| gsm8k_colar_ca [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] execution · [tensor shares checked](#saved-panel-verification) | 415/420/419 | 40.48 ± 1.13% | 21.94 ± 0.32% | 37.59 ± 0.81% |
| gsm8k_colar_c5 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] execution · [tensor shares checked](#saved-panel-verification) | 207/218/198 | 20.83 ± 0.63% | 24.88 ± 0.83% | 54.29 ± 0.20% |
| prosqa_route_b [ARTIFACT] | [BLOCKED] shortcut failure | 182/190/191 | 19.42 ± 1.81% | 16.16 ± 0.42% | 64.42 ± 1.41% |
| prosqa_colar_ca [ARTIFACT] | [BLOCKED] shortcut failure | 193/176/182 | 37.43 ± 0.64% | 14.41 ± 0.25% | 48.16 ± 0.53% |

| Model | Review status and scope | Base | Strip | Val | Val matched | Train | Train matched | Zero | Zero matched |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| gsm8k_route_b [ARTIFACT] · regraded | [UNVERIFIED — UNSCHEDULED] execution · [paired grades checked](#saved-panel-verification) | 41.80 ± 0.64% | 5.66 ± 0.12% | 1.67 ± 0.59% | 1.77 ± 0.52% | 1.42 ± 0.53% | 1.59 ± 0.27% | 2.02 ± 0.42% | 2.22 ± 0.19% |
| gsm8k_colar_ca [ARTIFACT] · regraded | [UNVERIFIED — UNSCHEDULED] execution · [paired grades checked](#saved-panel-verification) | 40.01 ± 0.12% | 5.31 ± 0.45% | 2.12 ± 0.53% | 2.00 ± 0.73% | 1.92 ± 0.73% | 1.52 ± 0.38% | 2.12 ± 0.33% | 2.20 ± 0.53% |
| gsm8k_colar_c5 [ARTIFACT] · regraded | [UNVERIFIED — UNSCHEDULED] execution · [paired grades checked](#saved-panel-verification) | 33.79 ± 0.82% | 5.26 ± 0.64% | 1.67 ± 0.50% | 1.87 ± 0.27% | 1.31 ± 0.09% | 1.09 ± 0.29% | 2.35 ± 0.20% | 3.03 ± 0.46% |
| prosqa_route_b [ARTIFACT] · regraded | [BLOCKED] shortcut failure | 96.53 ± 1.36% | 40.40 ± 15.95% | 43.93 ± 4.00% | 36.93 ± 4.73% | 39.20 ± 5.25% | 37.00 ± 6.61% | 30.73 ± 30.60% | 55.67 ± 21.77% |
| prosqa_colar_ca [ARTIFACT] · regraded | [BLOCKED] shortcut failure | 96.00 ± 0.72% | 2.07 ± 1.62% | 25.13 ± 16.15% | 26.20 ± 13.71% | 28.40 ± 9.31% | 25.27 ± 13.49% | 1.00 ± 1.73% | 0.20 ± 0.20% |

### 8f. Semantic edits and gradient diagnostics [POST-PLAN EXTENSION]

**Measurement** · V100 FP16. Semantic edits use 1156342, 1160525 and 1160526 [ARTIFACT] from `outputs/rank3_semantic_edit_fp16_20261227/summary_3seed_semantic_edit.json`.

**Limits** · Uptake uses eligible edits. Counterfactual outcomes use unique target cases. Gradient dimensions describe the cached trajectory only. Other diagnostic slices remain unverified.

| Seed | Review status and scope | Eligible | Unique target | Local uptake | Faithful answer | Copied operand error |
| --- | --- | --- | --- | --- | --- | --- |
| s0 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 419 | 398 | 98.09% | 74.12% | 24.62% |
| s1 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 411 | 392 | 97.08% | 74.74% | 23.47% |
| s2 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 428 | 407 | 97.43% | 73.22% | 24.57% |

| Model | Review status and scope | Job | Space | n at L=6 | Width | Mean dimensions at 95% gold gradient energy |
| --- | --- | --- | --- | --- | --- | --- |
| gsm8k_route_b [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 1160926 | pre_proj | 412 | 256 | 49.17 |
| gsm8k_route_b [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 1160926 | post_proj | 412 | 2048 | 129.83 |
| gsm8k_colar_ca [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 1160927 | post_proj | 423 | 2048 | 75.33 |
| gsm8k_colar_c5 [ARTIFACT] | [UNVERIFIED — UNSCHEDULED] diagnostic · [scope of recount](#claim-ledger) | 1160927 | post_proj | 203 | 2048 | 69.50 |
| prosqa_route_b [ARTIFACT] | [BLOCKED] shortcut failure | 1160546 | pre_proj | 182 | 256 | 2.67 |
| prosqa_route_b [ARTIFACT] | [BLOCKED] shortcut failure | 1160546 | post_proj | 182 | 2048 | 2.67 |
| prosqa_colar_ca [ARTIFACT] | [BLOCKED] shortcut failure | 1160546 | post_proj | 187 | 2048 | 1.83 |
| prosqa_colar_c5 [ARTIFACT] | [BLOCKED] shortcut failure | 1160546 | post_proj | 94 | 2048 | 2.00 |

## Active replacements

Each cell names its producing job. COMPLETED alone records execution. See the ledger for decisions. Check the [queue](#current-queue-snapshot-2026-12-28) for prerequisites. Hold three-seed comparisons until all inputs pass the evidence review. The answer replay evaluates frozen weights and cannot establish which training code created them.

| Dataset and measure | Method | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- | --- |
| GSM8K-Aug test answer | CoT SFT | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | CoT SFT | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | CoT SFT | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | No-CoT SFT | [PENDING — 1163023] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | No-CoT SFT | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | No-CoT SFT | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | Token-MTP c=5 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | Token-MTP c=5 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | Token-MTP c=5 | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | CoLaR + CA 12/4 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | CoLaR + CA 12/4 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | CoLaR + CA 12/4 | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | CoLaR c=5 | [PENDING — 1163023] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | CoLaR c=5 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | CoLaR c=5 | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | Compute-Aware Codec-Gen | [PENDING — 1163023] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | Compute-Aware Codec-Gen | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | Compute-Aware Codec-Gen | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| GSM8K-Aug test answer | CoLaR c=4 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| OOD math answer | CoLaR c=4 | [PENDING — 1163740] | [PENDING — 1163741] | [PENDING — 1163742] |
| GSM8K-Aug test latency and KV | CoLaR c=4 | [PENDING — 1163746] | [PENDING — 1163746] | [PENDING — 1163746] |
| ProntoQA v2 test answer | CoT SFT | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | CoT SFT | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | No-CoT SFT | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | No-CoT SFT | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | Token-MTP c=5 | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | Token-MTP c=5 | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | CoLaR + CA 12/4 | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | CoLaR + CA 12/4 | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | CoLaR c=5 | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | CoLaR c=5 | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | Compute-Aware Codec-Gen | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | Compute-Aware Codec-Gen | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| ProntoQA v2 test answer | Local codec R=5 | [PENDING — 1163743] | [PENDING — 1163744] | [PENDING — 1163745] |
| ProntoQA v2 test latency and KV | Local codec R=5 | [PENDING — 1163747] | [PENDING — 1163747] | [PENDING — 1163747] |
| GSM8K-Aug test, OOD math, latency and KV | CODI v2 | [PENDING — 1163033] | [PENDING — 1163044] | [PENDING — 1163055] |
| GSM8K-Aug EOS probe | CODI v2 | [PENDING — 1163034] | [PENDING — 1163045] | [PENDING — 1163056] |

### Earlier frozen-weight replays

Each row checks saved weights at bs=1. New outputs go under `outputs/review_frozen_<task>/`. The V100 FP16 backbone uses the four existing FP32 unified probes on nonempty traces. The A100 BF16 panels use validation, test and all three math OOD splits. Codec panels recompute validation and test ceilings plus test TF and FR. These jobs cannot repair a historical training defect.

| Task | Frozen models | Status |
| --- | --- | --- |
| unified | Unified probe (c=1, 2, 3, 5) | [COMPLETED — 1164634] |
| m1-0 | `local_colar_gen_r1_s0`, `causal_q_colar_gen_r1_s0` | [PENDING — 1164635] |
| residual-0 | `m2_local_colar_gen_r5_s0`, `m2_res_colar_gen_r5_lam0.02_s0`, `m2_res_colar_gen_r5_lam0.1_s0`, `m2_res_colar_gen_r5_lam0.5_s0` | [PENDING — 1164636] |
| c1-0 | `ta_idtok_colar_c2_s0`, `full_p2a_colar_c1_c2_cp2_s0`, `ta_idtok_colar_c3_s0`, `full_p2a_colar_c1_c3_cp3_s0` | [PENDING — 1164637] |
| c1-1 | `ta_idtok_colar_c2_s1`, `full_p2a_colar_c1_c2_cp2_s1`, `ta_idtok_colar_c3_s1`, `full_p2a_colar_c1_c3_cp3_s1` | [PENDING — 1164638] |
| c1-2 | `ta_idtok_colar_c2_s2`, `full_p2a_colar_c1_c2_cp2_s2`, `ta_idtok_colar_c3_s2`, `full_p2a_colar_c1_c3_cp3_s2` | [PENDING — 1164639] |
| m2-0 | `m2_colar_7mod_c5_s0`, `m2_colar_7mod_c4_s0`, `m2_colar_ca_b12_4_s0`, `m2_compute_aware_gen_b12_4_s0` | [PENDING — 1164640] |
| m2-1 | `m2_colar_7mod_c5_s1`, `m2_colar_7mod_c4_s1`, `m2_colar_ca_b12_4_s1`, `m2_compute_aware_gen_b12_4_s1` | [PENDING — 1164641] |
| m2-2 | `m2_colar_7mod_c5_s2`, `m2_colar_7mod_c4_s2`, `m2_colar_ca_b12_4_s2`, `m2_compute_aware_gen_b12_4_s2` | [PENDING — 1164642] |

### Measurement scope

- Full test answer accuracy counts correct answers over all examples, including parse failures. GSM8K-Aug has 1,319 examples and ProntoQA v2 has 800. OOD math covers SVAMP (300), GSM-Hard (1,319) and MultiArith (180, duplicates retained). Use the current numeric Decimal grader and normalized text matching for logic. Preserve raw predictions and report parse counts.
- M3 frozen non-CODI models use greedy A100 BF16 bs=1. The paired replay also runs bs=32 on the three seed-zero cells assigned to it. Each non-CODI timing job covers its listed methods and seeds on one full A100 BF16 using the same 200-example prefix, synchronized bs=1.
- CODI uses fixed final weights after ten epochs, A100 BF16, microbatch 8, effective batch 128, evaluation batch 32 and a separate bs=1 timing pass. The EOS probe uses a 40 GB A100 slice, 20,000 updates and batch 16. Review StepFull, ProbAll and Valid on the full test denominator.
- For every promoted mean report all three training seeds and sample SD (ddof=1). Keep ceiling, TF, free-running, error types, latent count, KV and both timing modes with the comparison. None can be inferred from answer accuracy.

## Current Queue Snapshot (2026-12-28)

Statuses reflect Slurm accounting by job ID. Live queue membership and dependencies require a separate scheduler check. The controller was unreachable during the saved-answer review.

Implementation SHA-256 `0e3d8856385a52c06c18a62cdae24925ffe3f744c3464d53eead6a2d872927cd`

Panel SHA-256 `9182f0426b87bd98b9a1b3db27de025c5b35a42945d9b4cce8824c4296b5b3e4`

Frozen evaluation SHA-256 `1ead5dec674932646ce316897b216f86bafb45c6556e69a8d5e46f50e188a48b`

Probe comparison SHA-256 `456f7e851edb80591d4c26c0440c77100daf7336ea85b912abfe593a49b82fe1`

BBH replay SHA-256 `dcbc9829eabb1a024761c7a1b9403ea16c06f9281e39234961796d5655384233`

BBH input manifest SHA-256 `8b1caa7c7573bd018c46daf13b238ab6d5c53766ef0ef5b120c89faaf798c498`

Review decisions SHA-256 `da16ff1b12c8bbcae9477a1d1e2396fd7996c3e2000d501c7065161cc6f55f0d`

Offline review SHA-256 `3e6a0f6ebfec3e7d687606e797b1d640aaaac27d718d003eec4d9889f709bd31`

Saved panel review SHA-256 `b1a0e60465fa4af2bc4b4fce197ed99b75bb816265a5cd1bda9aeb886c721b8d`

M3 metadata review SHA-256 `b8f6a94e2887fe64e51554fd7669544f6aac7b47d9d376b4b20ce05c6fd7bf3d`

M3 budget review SHA-256 `f2246ff1c225318546647b648e1d6c80c1e70ec7198025c340a3fd9f3adcf769`

Offline provenance SHA-256 `e6ef64fb21b0249dbe420b8a4cc6315180ada02f97a13877d6353468f3fdfd79`

Score recovery SHA-256 `9c747249ff0c93f0f92291b87cfb18b717f257de0e54b9801c2cda722a52520d`

Probe evidence SHA-256 `0f62b5ca4ab7fce4b8536d952a7232a80b05ad259542540458e52071d14686e5`

Historical evidence SHA-256 `7edaa272d90cde8d0e332fd3f6ae1af360be16b3ef23c9a677c0158ba3452974`

Answer decisions SHA-256 `ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356`

Prediction review SHA-256 `55ca71225cee9300dfaaad1ac852c374b60f8ce471014c9f087ba94f66d28b71`

Metric sources SHA-256 `a218e9c457f8b49938a38a2ba16c072e8d64f7f74bc17e74dac4ae567ca1c927`

CODI v2 OOD metrics are summaries. The registered evaluator saves raw answers for GSM8K test only. Keep OOD answer claims unverified until a separate prediction export permits independent grading. The paired Route B seed-zero evaluation does not include TF or ceiling. Its three-seed trace comparison therefore stays unverified.

The ten epoch allocations for each seed form a single training run. Each subsequent epoch and probe requires the prior job to finish successfully. The [protocol](docs/codi_protocol.md) lists output paths, gates and review steps.

- [PENDING — 1163023] `current/replay`
- [PENDING — 1163024] `current/epoch1-0`
- [PENDING — 1163025] `current/epoch2-0`
- [PENDING — 1163026] `current/epoch3-0`
- [PENDING — 1163027] `current/epoch4-0`
- [PENDING — 1163028] `current/epoch5-0`
- [PENDING — 1163029] `current/epoch6-0`
- [PENDING — 1163030] `current/epoch7-0`
- [PENDING — 1163031] `current/epoch8-0`
- [PENDING — 1163032] `current/epoch9-0`
- [PENDING — 1163033] `current/epoch10-0`
- [PENDING — 1163034] `current/probe-0`
- [PENDING — 1163035] `current/epoch1-1`
- [PENDING — 1163036] `current/epoch2-1`
- [PENDING — 1163037] `current/epoch3-1`
- [PENDING — 1163038] `current/epoch4-1`
- [PENDING — 1163039] `current/epoch5-1`
- [PENDING — 1163040] `current/epoch6-1`
- [PENDING — 1163041] `current/epoch7-1`
- [PENDING — 1163042] `current/epoch8-1`
- [PENDING — 1163043] `current/epoch9-1`
- [PENDING — 1163044] `current/epoch10-1`
- [PENDING — 1163045] `current/probe-1`
- [PENDING — 1163046] `current/epoch1-2`
- [PENDING — 1163047] `current/epoch2-2`
- [PENDING — 1163048] `current/epoch3-2`
- [PENDING — 1163049] `current/epoch4-2`
- [PENDING — 1163050] `current/epoch5-2`
- [PENDING — 1163051] `current/epoch6-2`
- [PENDING — 1163052] `current/epoch7-2`
- [PENDING — 1163053] `current/epoch8-2`
- [PENDING — 1163054] `current/epoch9-2`
- [PENDING — 1163055] `current/epoch10-2`
- [PENDING — 1163056] `current/probe-2`
- [PENDING — 1163740] `panel/gsm8k-0`
- [PENDING — 1163741] `panel/gsm8k-1`
- [PENDING — 1163742] `panel/gsm8k-2`
- [PENDING — 1163743] `panel/prontoqa-0`
- [PENDING — 1163744] `panel/prontoqa-1`
- [PENDING — 1163745] `panel/prontoqa-2`
- [PENDING — 1163746] `panel/timing-gsm8k`
- [PENDING — 1163747] `panel/timing-prontoqa`
- [COMPLETED — 1164634] `frozen/unified`
- [PENDING — 1164635] `frozen/m1-0`
- [PENDING — 1164636] `frozen/residual-0`
- [PENDING — 1164637] `frozen/c1-0`
- [PENDING — 1164638] `frozen/c1-1`
- [PENDING — 1164639] `frozen/c1-2`
- [PENDING — 1164640] `frozen/m2-0`
- [PENDING — 1164641] `frozen/m2-1`
- [PENDING — 1164642] `frozen/m2-2`

## Outstanding work outside active comparisons

### Diagnostics only

- [HISTORICAL — 1162832] [RUNNING — 1162832] ProntoQA CODI KD off ([POST-PLAN EXTENSION], unpinned launch).
- [HISTORICAL — 1162833] [RUNNING — 1162833] ProntoQA CODI lower learning rate ([POST-PLAN EXTENSION], unpinned launch).

### Exclusions and prerequisites

- Tables 1–4. The original unified probes, synthetic controls, data audits and C1 checks remain historical. The ledger identifies the separate CPU checks. Reconcile splits, training seeds, evaluator source and original launch evidence before reuse. Additional synthetic experiments are paused.
- Tables 5–6. M1 and M2 gate history, the optional causal variant and pilot comparisons lack current execution receipts. Preserve failed gates and single-seed caveats. No generator follows a failed reconstruction gate. No three-epoch CODI replacement is scheduled.
- Tables 7–8. ProntoQA CODI stays outside the summary pending collapse diagnosis. ProsQA (500) failed its shortcut audit. Neither has corrected CODI training queued. Historical probe, timing, error and efficiency cells outside the scopes listed above still need independent evidence.
- Tables 8a–8f and legacy CODI. The complete exploratory studies and superseded recipes remain archived. Missing historical log pairs cannot establish execution provenance. Do not merge v1 and v2 seeds.
- Treat figures, previously distributed reports, drafts and public summaries as historical until regenerated from approved cells. External checkpoints and anonymous packaging await release review.

## Recent Changelog

- 2026-12-29. Added [fraction sensitivity and logic answer checks](#offline-scoring-sensitivity). The original score exclusions and historical queue snapshot remain in effect.
- 2026-12-29. Checked [splits and selection](#dataset-and-selection-evidence) and marked [scoring exclusions](#scoring-exclusions). No score substitutions or job status changes.
- 2026-12-29. Reconciled [M3 training budgets](#m3-training-budgets) and traced revised answer summaries to their evaluation logs. The December 28 queue snapshot remains historical.
- 2026-12-29. Inspected [M3 headers](#m3-checkpoint-headers), replayed [reconstruction at both widths](#probe-width-comparison) and reconciled EOS score logs offline.
- 2026-12-29. Checked [GSM-Symbolic and Table 8e](#saved-panel-verification) offline. Queue labels retain the December 28 snapshot. No execution promotions.
- 2026-12-28. Added [offline file and padding checks](#offline-evidence-review). No scheduler refresh or execution promotions.
- 2026-12-28. Separated verified saved-answer calculations and BBH control differences from execution claims.
- 2026-12-28. Added metric-specific review decisions and separated CPU recounts from training claims.
- 2026-12-28. Updated the [unified probe replay](#unified-probe-replay) and added metric-specific review status to the recorded tables. Kept both sets of probe measurements.
- 2026-12-28. Added a separate frozen synthetic evaluation and checked single-slot transitions and semantic label denominators. Registered inference-only replays of earlier panels.
- 2026-12-28. Regraded historical predictions and checked paired fallback decisions. The original GSM-Hard and multi-slot rows remain in the archive at revision `fcd77a0`.
- 2026-12-28. Restored disk-derived Tables 1–8 and selected 8a–8f diagnostics. Separated artifact checks, current replay reviews and unscheduled gaps. Preserved the complete earlier log and its original claim ledger in the archive.
- 2026-12-28. Archived the previous log verbatim at revision `1624a13`. ProsQA v1 job 1153446 COMPLETED with exit 0:0 at the epoch budget boundary. Its continuations remain cancelled. The allocation did not produce a fixed-final result. See `logs/psq_codif_s0a_1153446.out`.
- The unstarted timing job 1163022 was cancelled. The replacement timing panels use the trainer’s explicit fallback for a null CoLaR generation limit. See the protocol for the original failure.

## External Recipe & Split Disclosures

See the [contract](docs/spec_contract.md) and [CODI comparison](docs/codi_protocol.md). The controlled setup uses Llama-3.2-1B-Instruct with seven LoRA targets. CoLaR uses fixed compression and greedy decoding. These runs do not establish numerical parity with published tables. Full historical disclosures accompany the archived tables.

The December 3 directive specifies seven LoRA targets and a matched CODI training budget. Both agree with the upstream GSM8K launcher. December 6 adds the CODI probe and retains CoLaR + CA.

**CODI v2 hold.** The [preflight review](docs/codi_protocol.md#preflight-decision) compares the reference and registered code. Microbatch normalization, AdamW decay groups and warmup differ without a plan directive. Keep the padding fix. Disclose the project splits, seeds, prompt spacing, grading and partial-window weighting separately. The snapshot records prior submissions. This review changes no jobs and certifies no scores.

The [Track A reconstruction diagnostic](docs/codi_protocol.md#offline-probe-comparison) uses CoLaR's square-root pooling rule and a project-specific trace layout. Upstream CoLaR (`4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4`) includes a separator and additional alignment padding. The diagnostic supplies a lower bound. Neither decoding width has been designated as the historical launch setting.
