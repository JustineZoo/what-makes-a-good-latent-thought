# CODI training and evaluation protocols

The baseline is a controlled adaptation of [zhenyi4/codi at 2c2314662c63e9f482ebc46614ffe9af17a241e5](https://github.com/zhenyi4/codi/tree/2c2314662c63e9f482ebc46614ffe9af17a241e5).

| Component | Reference | Local behavior and interpretation |
| --- | --- | --- |
| Dataset | `train.py:263–286,371` loads zen-E, filters raw question + cot + answer, then formats the target. | `dlm/data/gsm8k_aug.py:46–75` loads pinned whynlp splits and reconstructs steps. `dlm/train/train_codi.py:213–246,536–543` removes the answer prefix from the math length check in v2. Job `1153425` stdout line 1 shows 383,809 retained under v1. The offline comparison below confirms the retained training IDs. Check again on the compute host. Test-time prompt spacing differs. |
| Budget and seeds | `scripts/train_llama1b_gsm8k-aug.sh:12–43` uses seed 11, BF16, microbatch 32 with four accumulation steps, nominal batch 128, LR 8e-4 and KD weight 20. `train.py:122–136` targets seven projections. | The December 3 requirements for backbone, seven targets and matched GSM8K epochs agree with upstream. The project uses seeds 0–2 and its own evaluation splits. Logic adaptations are controlled comparisons. `scripts/current_runs.py:63–76` supplies the registered flags. Check the executed batch and dtype at startup. |
| Objective | `src/model.py:296–301,355–367,385–391` separates the no-gradient teacher for KD from teacher CE and divides SmoothL1 per layer by teacher SD. | `dlm/models/codi.py:368–383,398–416,480–494` uses independent teacher passes in faithful v2. V1 reused one dropout realization. SD is computed in FP32 with a floor per microbatch. Different microbatch sizes change normalization even at the same effective batch. Numerical parity with 32×4 remains unverified. |
| Partial windows | The reference launcher delegates accumulation to Trainer. | `dlm/train/train_codi.py:193–201,652–656,684–713` retains the final short batch in v2 and weights each mean loss by actual samples in its optimizer window. Global token normalization can differ. V1 dropped short batches and divided by nominal accumulation. Skipped FP16 updates do not advance the schedule. The local cosine scheduler at `:464–474` is independent of Trainer rounding. |
| Decoding | `test.py:132,193,245–257,323–336` normalizes question spacing, allows 256 generated tokens, slices resized vocabulary minus one and uses the final numeric match. | `dlm/models/codi.py:82–89,510–514,557–577` uses 256 and original size plus two in faithful v2, including PAD and BOT but excluding EOT. V1 uses 32 and the original vocabulary. Both use explicit masks and positions. `dlm/train/train_codi.py:137–146,355–394,430` uses greedy extraction with the project grader. Strict final-field parsing and controlled OOD sets differ from upstream. Published-table reproduction remains unverified. |

## Preflight decision

**HOLD for new GPU runs, December 30.** This review covers the GSM8K launcher at development commit `da8c72c`, implementation `0e3d8856385a52c06c18a62cdae24925ffe3f744c3464d53eead6a2d872927cd`. A documentation hold has no effect on the scheduler. Recheck the December 28 register before allowing any old chain to start. Do not promote older results or continue a run with a changed objective.

### Authority and scope

The Research notebook M3 plan and December 3 email require the shared Llama backbone, seven LoRA projections, a matched epoch budget and validation-only selection. December 6 requests ProbAll, StepFull, Valid and GSM-Hard. The [official launcher](https://github.com/zhenyi4/codi/blob/2c2314662c63e9f482ebc46614ffe9af17a241e5/scripts/train_llama1b_gsm8k-aug.sh#L12-L43) already uses this backbone and ten epochs. Its [LoRA configuration](https://github.com/zhenyi4/codi/blob/2c2314662c63e9f482ebc46614ffe9af17a241e5/train.py#L119-L138) includes all seven projections. The evaluation probe is a project addition (`scripts/current_runs.py:124–125`, `dlm/eval/eval_codi_probe.py:116–175,218–262`). It measures free-running trace recovery. CODI lacks a separate codec ceiling and teacher-forced generator. Retain the fixed endpoint and any validation-selected endpoint separately. Keep both logic tracks on hold.

The [paper](https://arxiv.org/pdf/2502.21074v3) describes L1 in §3 and assigns the distillation coefficient to β in Eq. 1. Appendix A calls the Llama weight γ. Follow the executable recipe for these ambiguities. The [model](https://github.com/zhenyi4/codi/blob/2c2314662c63e9f482ebc46614ffe9af17a241e5/src/model.py#L355-L400) divides SmoothL1 by each teacher layer's sample SD, averages all returned layers and weights distillation by 20. Both cross-entropies have unit weight. The local objective agrees on those choices.

### Differences to resolve before committing compute

- **Microbatch size.** The registered 8 × 16 and reference 32 × 4 both process 128 examples per full update. The KD denominator and CE reductions depend on the microbatch. The counterexample in `tests/test_codi_preflight.py` demonstrates different loss values. Restore 32 × 4 and check peak memory with the longest retained examples. Disclose any smaller batch as a new adaptation. No directive requires 8 × 16.
- **AdamW and warmup.** The pinned [Trainer 4.52.4](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/trainer.py#L1189-L1229) exempts projection biases and LayerNorm from decay. Local `dlm/train/train_codi.py:659–664` decays all trainables. The [cosine schedule](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/optimization.py#L132-L138) starts at zero with [ceiling rounding](https://github.com/huggingface/transformers/blob/v4.52.4/src/transformers/training_args.py#L2466-L2471). Lines 464–472 and 700–702 start one warmup increment early. Both count 900 warmup steps here. Align the decay groups and schedule before launch.
- **Keep and disclose safeguards.** Sample weighting of the final 76 examples avoids underweighting the last update. Upstream Trainer divides by the nominal accumulation count (`trainer.py:3781–3784`). Keep explicit masks and positions throughout the cached rollout. The upstream default omits the mask after the prompt. Even `fix_attn_mask=True` leaves the recurrent calls at `src/model.py:334` unmasked. Keep the FP32 SD floor. Different dropout call order, shuffle implementation and package versions preclude a claim of identical trajectories.
- **Scoring.** Retain raw questions and strict grading for matched project comparisons. Export every OOD prediction. For a reference comparison also run the official whitespace transform and last-number grader on a separate, clearly labelled evaluation. Use singleton decoding as a control. Investigate the full set of prediction flips before reporting tight margins. See [OOD split differences](offline_provenance.md). The v2 job saves only summary metrics on OOD.
- **Release gate.** Recheck submitted code, hashes, dependencies, data and the base mirror. Use fresh paths and separate source fingerprints for a revised cohort. Before long runs, exercise a BF16 forward/backward without an update on A100, check memory, verify every trainable and special tensor after checkpoint reload, test a resume boundary, and compare singleton and batched decoding. Keep the existing evidence bound to its original source. A partial checkpoint can slip through a permissive load (`dlm/train/resume_utils.py:61`, `dlm/eval/eval_codi_probe.py:227`).

### Offline evidence, December 30

The [input check](../scripts/check_codi_inputs.py) compares the local Arrow files at whynlp revision `62440e946e84a628b900b1777447cb06e31cad94` with [zen-E training data](https://huggingface.co/datasets/zen-E/GSM8k-Aug/tree/c4972fba71a612e2089d8fb10f78caa01c740083) and [GSM8K main test](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main). The tokenizer and config MD5s match the AIDA mirror. Supply local directories and downloaded files to rerun offline.

```sh
python -m scripts.check_codi_inputs --tokenizer "$TOKENIZER_DIR" --arrow-dir "$ARROW_DIR" \
    --zen-train "$ZEN_TRAIN_JSON" --main-test "$MAIN_TEST_PARQUET"
```

The split check passed on 385,620 / 500 / 1,319 rows. Training question, joined trace, shortened trace and answer matched row by row. Both filters retained 383,820 examples, giving 2,999 updates per epoch. SHA-256 of the ordered zero-based IDs, one per line with final LF, was `7a7a6c65b4f4c4f0d6aaa0b97205a89bfc52f26b2a5bb0fea2f15d316ee9bea2`. All test questions and numeric labels matched before the reference spacing transform. That transform changed 336 token sequences.

Two CPU diagnostics used Transformers 5.24.0 and PEFT 0.22.0. Upstream pins 4.52.4 and 0.15.2. The checks establish mechanism-level evidence only.

1. A two-layer random Llama with the real tokenizer and LoRA, dropout disabled, used the first two training rows and upstream preprocessing. On row zero alone, both implementations agreed on CE terms and normalized KD. The largest absolute difference across 34 gradient tensors was below 1e-8. No optimizer step ran. On the padded pair the official default loss differed. Enabling the upstream mask option matched total loss at displayed precision on this pair.
2. The [released checkpoint](https://huggingface.co/zen-E/CODI-llama3.2-1b-Instruct/tree/b2c88ba224b06b12b52ef39b87f794b98a6eb1c8) matched SHA-256 `c6d4b4b096f03fafca18409a4a7535ac9539f558ed741b31878fecadb40ed23b`. Remap projection names, take BOT and EOT from the resized embeddings, exclude four unused `dynamic_cls` tensors and require a strict load. The upstream decoding loop ran on CPU with a singleton shape repair at `test.py:261`. Both paths emitted identical token sequences on the first three normalized test prompts individually. On the same batch of three, the third answer changed from 40000 to 50000 upstream. Passing the prefix mask through all cached steps alone restored 40000. Gold was 70000. Both versions missed this item. These three examples cannot establish published accuracy or GPU parity.

## Restart and evaluation rules

The registered cohort uses `--recipe faithful --protocol v2`. Hold new submissions pending review. Existing unversioned resumes imply v1. The directory marker prevents protocol changes within a chain (`dlm/train/train_codi.py:595–611`). Running processes keep imported code. A later launch reads current files, including stricter answer parsing. Treat cross-revision validation histories as diagnostic and rescore matched final checkpoints before comparing. Never pool v1 and v2 seeds.

`best_val.pt` is diagnostic and advances only on strict validation improvement. Its displaced inode is retained as a peak snapshot. Fixed-epoch `codi_final.pt` and periodic snapshots are create-only (`dlm/train/train_codi.py:104–134,203–210,727–730,747–759,797–800`). `resume_latest.pt` remains rolling restart state. If the final file exists without a summary, recover with evaluation only in a separate destination.

Downstream evaluation requires explicit faithful metadata (`dlm/train/train_codi.py:186–191`). Causal and redundancy caches use a separate `faithful_codi/` subdirectory and require the corresponding run metrics. Exclude legacy caches and numeric baselines.


## M3 execution and verification

The [queue register](../results_log.md#current-queue-snapshot-2026-12-28) identifies each submitted task. The active launcher is `run_current.sbatch`. For each GSM8K seed the ten epochs form one training run. Each allocation executes one epoch using the same full schedule. It stores the epoch boundary, checks the optimizer step count and writes a receipt. The next allocation checks the predecessor hash and retains the previous restart file by hard link before the atomic replacement. Final evaluation and the fixed-EOS probe depend on the fixed final epoch. Preserve old directories for diagnostic use.

The SHA-256 pin in the log covers the wrapper, all Python files under `dlm/` and the launch and evaluation modules listed in `scripts/current_runs.py`. It excludes installed packages, the driver, the base model mirror and earlier jobs already in memory. If tracked execution code changes, review the diff and its effect on all affected jobs before replacing the pin. A new hash cannot retroactively certify old weights.

## Review of saved weights

The [active log](../results_log.md) maps a measurement and training seed to the allocation producing it. The old [tables and claim ledger](../results_log_archive.md#pre-certification-snapshot-1624a13) remain verbatim with their original JobIDs. Their historical qualification applies to every row, footnote and comparison, including the previous queue snapshot. The verifier hashes that snapshot and still checks the old metric manifest and recomputes the archived non-CODI answer summaries. This preserves the distinction between arithmetic agreement and current execution evidence.

| Register entry | Output relative to `outputs/` | Scope |
| --- | --- | --- |
| `current/epochN-S` | `m3_gsm8k_codi_faithful_k6_10ep_v2_sS/` | Epoch receipts, retained boundaries, fixed final predictions and OOD evaluation |
| `current/probe-S` | Same seed directory | EOS probe on the fixed final checkpoint |
| `current/replay` | `review_v2_replay/` | Matched seed-zero math predictions at bs=1 and bs=32 |
| `panel/DATASET-S` | `review_full_DATASET-S/` | Greedy bs=1 test answers on frozen weights. Math jobs include OOD and skip the three in-domain cells owned by the paired replay |
| `panel/timing-DATASET` | `review_full_timing-DATASET/` | Synchronized timing and KV on one A100 per dataset, across the same seven non-CODI families and three seeds |
| `frozen/unified` | `review_frozen_unified/` | Inference with existing unified decoders only. Missing inputs stop evaluation. |
| `frozen/TASK` | `review_frozen_TASK/` | C1, M1 and M2 validation, test and OOD answers with optional codec ceilings and test traces |

Use `run_replay_panel.sbatch` for the new panels. It pins the existing model source tree, the new caller, the submitted wrapper and the input manifest. It refuses existing destinations. The old `run_current.sbatch timing` entry is retired. Its loader in `scripts/bench_m3_bs1_matched.py` converts an explicit null generation bound to an integer. The replacement uses the trainer's null handling in `dlm/train/train_phase2_colar.py`. Keep the old files unchanged while unrelated jobs are pinned to them.

The earliest GSM8K Token-MTP checkpoint has no dataset key. The loader permits only the exact seed-zero digest recorded in both manifests. The training chain ends in `logs/m3_mtp_10ep_5_1104972.out`, which names the evaluation split and seed. This exception identifies the weights for replay. It cannot establish the original grader or import revision. Likewise, a successful answer replay gives no authority to re-use old latency, KV, reconstruction or probe measurements.

## Refresh and evidence review

1. On AIDA run `python -m scripts.results_book` to print a proposed refresh. Review scheduler transitions against `squeue`, `scontrol`, `sacct` and the output and error logs. The command never writes the log or changes the queue. Transfer the reviewed proposal for a local edit and mirror it back. A failed or cancelled required task needs triage and a new explicit registration.
2. For a completed non-CODI answer cohort, compare all predictions with the ordered split, review the gates, version, grader, parse failures, device, recipe and logs, and confirm the three seed receipts. Record the reviewed entries in `configs/reviewed_answers.json` under `split/family` in seed order. Each entry requires `job` as a string, `implementation`, `receipt_sha256`, `correct` and `parsed`. Render with `scripts.results_book.render` after adding reviews. Only that reviewed metric may move to the current claim ledger. Use the metric-specific checks below for the other measures.
3. Run `python scripts/verify_results_log.py --check-sacct --require-local-logs --require-local-outputs --pre-run --sbatch run_current.sbatch run_replay_panel.sbatch run_frozen_eval.sbatch` on an allocated CPU. The full check verifies input hashes, scheduler state, submitted code, receipts and counts. It independently grades reviewed raw answers. The source-only pre-commit check cannot certify execution. Never use the pre-submission preparation mode for a completed register.
4. Keep three-seed accuracy summaries distinct from selection decisions. A passing register with pending jobs authorizes no publication of their outcomes. Regenerate figures and narrative only after the relevant reviews.

## Historical rescoring and citation checks

The ordinary disk gate checks consistency at the recorded scope. Add `--require-current` to the full command above to require citation readiness. It exits nonzero while any registered evaluation is incomplete, a three-seed M3 answer review is absent, or the log contains historical-only evidence or blocked gates. Use the diagnostic output to identify which evidence is still needed. Retain historical measurements and caveats during review.

- `python -m scripts.regrade_records outputs NEW_FILE.json` independently extracts answers from the saved generations. The file must be new. Compare the counts, input hashes and changed indices with [the recorded predictions](../configs/recorded_predictions.json). GSM-Hard uses strict Decimal equality. The single-slot study checks transitions against cached **extracted** answers. Its flip field counts a change of correctness. The multi-slot study grades decoded strings using its own normalization.
- For BBH, use an isolated working directory containing the original `outputs/` paths, set `PYTHONPATH` to the development checkout, and run `OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python -m scripts.recheck_synthetic NEW_DIRECTORY "$PYTHONPATH/configs/bbh_inputs.sha256"` on a CPU workstation. Keep the original evaluation and each replay separate. Compare the new directory with the full record using `scripts.check_synthetic.compare_repeat(weights_root, replay_dir)` before recording a review. The CPU generator noise resets per depth and evaluation seed. A single-example smoke test cannot prove batch equivalence.
- The frozen evaluations check the external model, weights, target modules, gate and dataset order before inference where applicable. The receipt records the exact files and implementation. Historical measurement code is pinned by the submitted fingerprint. Recheck the fingerprint before changing a dependency of queued work. After completion, compare counts and paired examples for each metric before approving any replacements.

## Row status and completed probes

Run `python -m scripts.results_book` on the artifact host for a read-only refresh proposal. The renderer maps the model, seed and metric to the registered tasks. Pending tasks show **replacement queued**, running tasks show **verification in progress**, and a complete set of producers without a decision shows **review due**. A finished component of a mixed cohort remains an input. The queue section retains each actual Slurm state. Failed gates, shortcut failures and unresolved probe differences stay **blocked**. Approval applies only to the exact reviewed metric in the claim ledger.

The [status renderer](../scripts/result_status.py) adds a separate column to the historical measurement tables. It preserves the original signed measurement text for disk reconstruction. The verifier compares the regenerated column, every raw cell and the current scheduler register. Use `scripts.results_book.check_document` for a labeled log. The low-level historical extractor takes `scripts.result_status.raw_document(text)` as its input.

For the unified probe, compare the replay and original at each compression factor and for each of reconstruction, teacher forcing and free running. The [comparison record](../configs/unified_replay.json) stores those rates in that order. Check the raw files, receipt, original evaluation settings, batch padding and decoding before resolving a mismatch. Preserve both observations during review.


## Reviewing a measurement

Use an allocated CPU on the artifact host with the project environment, the offline dataset cache and the development checkout. Refresh the job register first. Run the full checks before taking a decision.

```bash
python scripts/verify_results_log.py --check-sacct --require-local-logs --require-local-outputs --review-queue
```

The report groups work by metric, split and model. A timing job covers all three seeds. The paired replay supplies only its assigned seed-zero test predictions. The verifier checks submitted implementations, completed receipts, raw hashes and the registered producers. It rejects a stale queue snapshot. It never edits files or grants approval.

For a group marked due, append `--propose answer/gsm8k/route_b` or another listed key. Inspect the selected files, implementation, checkpoint lineage, split, gates and actual execution flags against the current plan. Resolve discrepancies with earlier scores before accepting a replacement. Keep contrary evidence and failed gates visible. A successful recount cannot establish the provenance of the original training code.

| Scope | Evidence required | Limit of the decision |
| --- | --- | --- |
| `answer`, `frozen`, `codi` | Ordered gold and question digest, full denominator, independent raw regrade and parse counts. GSM-Hard uses exact Decimal comparison. | Answer accuracy only. A one-checkpoint pilot remains a pilot. CODI OOD summaries lack saved generations. |
| `length` | Per-example latent counts and agreement with the mean | Includes all examples, including incorrect answers. |
| `timing` | Synchronized bs=1 elapsed seconds, prefix length, KV tokens and pinned model configuration | Theoretical BF16 cache in KiB. Excludes batched latency and peak allocator use. |
| `gate`, `ceiling`, `trace`, `probe` | Validation reconstruction threshold, complete trace denominators, step and problem rates, fixed EOS settings for CODI | Only the measures emitted by the producer. The disk gate recomputes free-running recovery and decodability from saved codec traces. Summary checks alone cannot establish independent example-level parity. |
| `cpu/data` | Recount nonblank steps from the offline splits and compare with the saved audit JSON, stdout, stderr and Slurm exit | Counts only. Neither token identity nor actual target modules are established. |
| `cpu/bbh` | Repeat the frozen CPU evaluation in isolation. Match every prediction hash and correctness mask, input hashes, evaluation seeds, and reconstruction counts. | Final state for the pinned checkpoints only. File labels alone cannot establish the training seed or training budget. |
| Historical recounts | Regrade saved predictions, pair cascade decisions and interventions, and reconcile semantic label counts. | Diagnostic arithmetic only. These checks never promote the originating models or causal claims. |

Keep reviewed M3 answer entries in `configs/reviewed_answers.json`. Other accepted proposals go under `metrics` in [the review register](../configs/reviewed_metrics.json). Each record binds all producing receipts in seed order. For CPU evidence, review the matching input and source hashes under `cpu` separately. Never copy a proposal to the register before scientific review. Store decisions in the development checkout, regenerate the log, inspect the diff and mirror both to the artifact host. Repeat the full checks.

Use `--require-scope` with a reviewed key to check a particular measurement. A pilot, an incomplete cohort or an unknown key fails this check. `--require-current` is stricter and continues to reject a log with unresolved historical evidence. For a paper comparison, review the required companion metrics and disclosures together. A single approved number cannot establish that the entire comparison follows the plan.

### Reusing earlier evidence

The [historical review register](../configs/historical_reviews.json) separates saved-answer grading from execution evidence. To check the arithmetic for a three-file cohort, append `--require-scope saved/test/m3_cot_10ep` to the full verifier command above. Substitute the split and run prefix from the grading table. This scope verifies the current grader on saved strings. It grants no approval to `answer/gsm8k/cot`, latency, trace recovery or the original training recipe. The disk check requires the pinned grader, raw prediction hashes, ordered questions and gold labels, successful accounting, paired transcripts and a direct score line for each file. A resume message cannot establish the source of a skipped file. The BBH controls inherit the frozen CPU replay's scope and use its integer totals before rounding.

An earlier three-seed M3 evaluation can support a current answer cell when all three jobs used the full panel protocol. Review the launch, weights, data, gates and method first. Preserve each complete original output directory under `outputs/review_archive/<jobid>/` along with the original Slurm stdout and stderr in `logs/`. Record the same split/family key and ordered receipt records as for reviewed answers under `executions`. The verifier checks the submitted task, implementation fingerprint including the input manifest, bs=1 A100 BF16 launch, exit status, completion marker, receipt and output hashes, full split and independent regrade. Unrelated Git commits do not change this fingerprint. A source-only check cannot confirm an execution. A missing receipt, mixed panel and paired replay, or an unbound implementation leaves the execution unverified. Review queue coverage independently before retiring work.

## Offline evidence review

Use a local CPU with a private copy of the pinned data. The [record](../configs/offline_review.json) contains hashes and aggregate checks. The commands read files without starting jobs or importing model training entrypoints as programs. Run from the development checkout. Set `ARTIFACTS` to a directory containing `outputs/` and `data/`, `DATASETS` to the cached Hugging Face datasets directory, and `WEIGHTS` to the root containing the pinned `colar/` tokenizer and config and `outputs/track_a_unified_probe/` weights.

```bash
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m scripts.check_offline_results --root "$ARTIFACTS" --cache "$DATASETS" \
  --model-config "$WEIGHTS/colar/models/llms/Llama-3.2-1B-Instruct/config.json" \
  --probe-root "$WEIGHTS" --compare
```

Omit `--probe-root` to run only the dataset and file checks. The verifier checks the [metric manifest](../configs/metric_sources.sha256), recomputes both logic shortcut reports and compares parsed gold-step denominators against the raw data. ProntoQA v2 counts normalized sentences, so a stored step containing two sentences contributes twice. The ProsQA files also matched the three official [Coconut data files](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/data) byte for byte. ProntoQA v2 checks cover the installed splits only.

The score checks require integral answer counts, error totals and latent totals where present. The sample check regrades the five stored strings in each selected generator summary with CODI-specific extraction where appropriate and exact Decimal equality for GSM-Hard. OOD and component counts overlap. Historical summaries can include obsolete protocols. Timing checks use recorded elapsed time, mean cache tokens and the pinned model dimensions. The matched panels exclude CODI and the additional verification arm. None of these calculations identifies the original executable or proves that an old measurement used synchronized timing.

For Table 1 the diagnostic holds weights and examples fixed. It compares an unpadded singleton, the same singleton padded to its original eight-example batch width, and the batch itself. It uses the decoder's stored tied embedding for input, with FP16 compression and FP32 decoding. It does not load the language model. The [unified evaluator](../scripts/run_unified_colar_probe.py#L70-L91) derives both query count and the free-running latent cap from gold batch width. [Positional embeddings](../dlm/eval/colar_probe.py#L53-L60) and [unmasked attention](../dlm/concept/decoder.py#L37-L47) let a change in width affect positions inside the real trace. The comparison isolates the joint effect of changing padded input and decoder width. It does not separate those two effects.

Use `python -m scripts.check_probe_padding --root "$WEIGHTS" --arrow "$TEST_ARROW" --factor 2` to inspect per-example decisions. The first eight nonempty examples are a diagnostic subset. Padded and unpadded singleton step scores differed at zero-based index 3 for factor 2 and indices 0 and 1 for factor 3. Original batch size and dtype remain unconfirmed. Before using the table, resolve the intended length convention and compare all three modes on the same examples and precision with saved decoders. Keep the two historical observations separate.

### Saved panels in Tables 8 and 8e

Use the same CPU environment and include the original paired transcripts under `$ARTIFACTS/logs/`. Run this command from the development checkout.

```bash
python -m scripts.check_saved_panels --root "$ARTIFACTS"
```

The command regrades the [saved prediction files](../configs/recorded_predictions.json) and compares the [panel record](../configs/saved_panels.json) with the files on disk. The source check covers the implementation and recorded evidence. The disk check also requires matching file hashes. The optional `--candidate` prints a proposed record for review. It grants no approval.

For GSM-Symbolic the checker matches each prediction to the ordered question and gold in the cached test split. It recomputes template, instance and seed means, population SD and sample SD. A repeated question with the same gold counts once per original row. Conflicting gold labels fail the check.

For Table 8e the checker matches baseline question hashes after whitespace normalization and pairs the saved answers with the intervention baseline. It reads cached trajectories on CPU and selects exactly six slots. After subtracting the grand mean vector, it computes the mean squared norms of the slot means, example means and residuals, each divided by total centered mean squared norm. These shares describe the cached vectors. Reproducing them cannot establish how the original model generated those vectors.

Each `arms` array in the record lists the jobs that printed the original scores in `arm_order`. The indicated producer can differ from the job that wrote the final summary. The checker requires one matching score line per condition. A later smoke check can reuse an earlier cache. Treat the recorded smoke failures and the missing independent intervention question hashes as limitations on reuse. Successful offline checks leave scheduler status and execution approval unchanged.

### Offline probe comparison

Track A asks for one probe architecture at compression factors 1, 2, 3 and 5, with reconstruction reported as a lower bound. This CPU diagnostic compares reconstruction protocols for the same saved decoder at each factor. The single probe per factor and overlapping test examples do not supply independent training seeds. Keep the evaluation separate from the CODI and EOS comparisons.

The [CoLaR implementation at 4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4](https://github.com/xiaomi-research/colar/blob/4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4/src/models/colar.py#L94-L158) uses a separator, left alignment padding and a masked sum divided by the square root of the valid token count plus epsilon when configured. Factor 1 bypasses pooling. The [project probe](../scripts/run_unified_colar_probe.py#L34-L91) joins nonempty steps with newlines and right-pads the trace without the upstream training separator. The [pooling helper](../dlm/eval/colar_probe.py#L63-L88) uses the same mathematical reduction with a denominator cast to the embedding dtype. The probe is a project diagnostic. Its input layout and decoder are distinct from the full upstream training pipeline.

Run from the development checkout on a local CPU with the offline variables above. Use the pinned GSM8K-Aug test Arrow file, the four original probe weights and a fresh private directory. The script never writes to a checkpoint. The final command also needs the original EOS score transcripts and JSONs under the artifact root.

```bash
TRIALS=$(mktemp -d)
export OMP_NUM_THREADS=7 MKL_NUM_THREADS=7
for c in 1 2 3 5
do
    python -m scripts.check_probe_padding --root "$WEIGHTS" --arrow "$TEST_ARROW" --factor "$c" > "$TRIALS/pad$c.json"
    python -m scripts.replay_probe_width --root "$WEIGHTS" --arrow "$TEST_ARROW" --factor "$c" > "$TRIALS/f$c.json"
done
python -m scripts.check_probe_evidence --root "$ARTIFACTS" --trials "$TRIALS" --pilot "$TRIALS"
```

Each trace runs through the decoder once alone and once in its consecutive batch. Only the final vocabulary projection combines the two outputs. The checker compares token hashes against direct projection for the first batch. It records a digest over every paired score, token hash and width. CPU libraries and precision can affect near ties. The check cannot identify the historical batch size or resolve teacher-forced and free-running differences. Preserve the unrounded residuals. For a subsequent matched evaluation, use the same test order, precision and length convention across all modes, save individual predictions and retain both historical observations.

The [EOS check](../scripts/check_probe_evidence.py) reconstructs each printed line, checks step denominators and reads probe training and reuse messages. The full verifier checks these files and the recorded implementation. Repeating the CPU decoder comparison requires the separate command above.

### M3 header verification

Use `python -m scripts.check_replay_metadata` from the artifact checkout. This reads adapter configs, safetensors headers and PyTorch archive metadata without deserializing tensors. It checks paired LoRA keys, the stored recipe fields available for each format, codec references and validation gates. Full-file hashes remain part of the replay checks.

Yingheng's December 3 directive specifies seven LoRA targets going forward and a matched CODI budget. The December 6 update retains mean-pooled CoLaR + CA and requests CODI ProbAll, StepFull and Valid. The [official CoLaR configuration](https://github.com/xiaomi-research/colar/blob/4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4/src/configs/models/colar.yaml#L11-L39) specifies rank 128 and alpha 32. The project uses controlled budgets and greedy scoring. Preserve the separate upstream comparison and the distinction between configured settings and executed training. Validation-only selection still requires run records.

### M3 training budgets

Run `python -m scripts.check_m3_budgets --root "$ARTIFACTS"` from the repository root to compare training transcripts, summaries and adapter metrics with the [per-seed record](../configs/m3_budgets.json). Add `--read-steps` on an allocated CPU to reread the scalar tensors in every resume archive. The full artifact verifier includes this step. The source-only verifier checks the reviewed record and code hashes. Neither the budget script nor the source-only check queries the scheduler.

The [resume writer](../dlm/train/resume_utils.py#L33-L44) stores the epoch, training loop counter and optimizer separately. The current [baseline](../dlm/train/train_llm_baseline.py#L270-L284), [CoLaR](../dlm/train/train_phase2_colar.py#L583-L607), [Token-MTP](../dlm/train/train_phase2_token_mtp.py#L348-L372) and [codec generator](../dlm/train/train_colar_codec_gen.py#L423-L434) loops advance `update_step` after calling the scaler, even if the optimizer skips a step. The archives show differences between counters. They cannot establish which steps differed or why. The field `raw_progress` preserves `tokens_seen` literally. Some trainers count questions, others count tokens, and some saved values are zero.

Each chain starts at the first printed update. A continuation must report its restored path, epoch and counter. For a timeout the last printed update sets a lower bound on discarded work relative to the restored boundary. The summary check compares the saved text against the last training output. Where it differs, the checker requires the later evaluation output for the same model and checks the four named answer percentages. The comparison excludes later scoring changes.

The [reader](../scripts/check_m3_budgets.py) parses the observed archive layout without unpickling models. For PyTorch final weights it compares stored entry lengths and CRCs against the resume file. The adapter check uses the saved path and metrics. Neither check establishes full tensor identity, validation-only selection or the code revision used at training time.
