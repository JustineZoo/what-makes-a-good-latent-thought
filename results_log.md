# Results Log

## Changelog
- **2026-12-08 (Pass 2 full audit & re-eval cleanup, `93 passed` on `aida`):**
  - **Code & `.sbatch` fixes:** Fixed `dlm/data/ood_math.py` `_clean_numeric_answer` (`:.6g` scientific truncation broke `97/1,319` `GSM-Hard` targets beyond `rel_tol=1e-6` → `:.6f` / `:.12g`; regression test in `tests/test_phase2d_data.py`). Fixed Track-A external `CoLaR` probe `gen_out[3]` active-latent binary mask handling via `slice_fr_latents` + masked `tf_comp` (`dlm/eval/colar_probe.py`, `scripts/run_unified_colar_probe.py`, `dlm/eval/step_boundary_probe.py`; regression test in `tests/test_step_boundary_probe.py`). Added `identical_tokens` and `epochs` to `tok_key` cache in `dlm/eval/eval_phase2_suite.py`, `.parent.mkdir(parents=True, exist_ok=True)` in `dlm/train/train_llm_baseline.py`, fixed 3-tuple return annotation in `dlm/models/phase2_colar.py`, and hardened `.sbatch` offline flags (`HF_HUB_OFFLINE=1`, `HF_DATASETS_OFFLINE=1`), V100 `--gres` in `run_step_boundary_probe.sbatch`, and abort guards in `run_m3_prosqa_gated.sbatch`.
  - **Re-eval `1106521` (`p2c_token_mtp_c5_s0..s2`, legacy `3 ep`, `2-mod`, `ExitCode 0:0`, `14m 45s`):** Re-evaluating saved checkpoints with fixed batched `position_ids` + `ood_math.py` gives **`24.94 ± 1.00%`** GSM8K Test (`23.81, 25.32, 25.70`; `#L=6.16 ± 0.08`, `KV=103.6 ± 0.3 tok / 3316.0 ± 10.6 KB`), **`SVAMP 44.11 ± 2.14%`** (`45.00, 45.67, 41.67`), **`GSM-Hard 5.31 ± 0.57%`** (`4.78, 5.23, 5.91`), **`MultiArith 84.44 ± 0.56%`** (`84.44, 85.00, 83.89`).
  - **Re-eval `1106523` (`track_a_unified_probe`, `gen_out[3]` active-latent mask, `ExitCode 0:0`, `9m 34s`):** Updated Table 1 below (`FR` `46.83, 42.17, 37.73, 32.80%`; all within `<= 0.11` pp of prior values, confirming `FR/Recon = 0.43–0.48×`).
  - **Re-eval `1106527` + `1106531` (`fix_gsm_hard_m3_colar`, `1106531 ExitCode 0:0`, `7m 48s`):** Re-scored all 8 completed M3 GSM8K runs on `GSM-Hard` (`n=1,319`) under fixed `ood_math.py`; every score held exact (`CoT 14.71%`, `Route B 10.16%`, `Token-MTP 9.10%`, `CoLaR+CA s0/s1 8.87% / 9.10% = 8.98%`, `CoLaR c=5 8.04%`, `CoLaR c=4 7.81%`, `No-CoT 6.29%`).
- **2026-12-08 (early AM)**: **Full codebase + `.sbatch` audit fixes (`92 passed` on `aida`), re-evaluated `m3_mtp_c5_10ep_s0` (`40.79%`, `1106480`, `0:0`), plus M3 GSM8K `Route B 10-ep s0` (`41.70%`, `1104714`) & `1105334` `bs=1` telemetry!**
  - **Code audit fixes (`phase2_token_mtp.py`, `colar_probe.py`, `run_unified_colar_probe.py`, `step_boundary_probe.py`, `eval_phase2_suite.py`, `backfill_problem_decodability.py`, `refresh_affected_evals.py`, `.sbatch`):**
    - Fixed `Phase2TokenMTP.mtp_generate` missing `position_ids=get_position_ids_from_attention_mask(q_mask)` on left-padded batched prefill (`B > 1` RoPE collision; regression test added). Re-evaluating saved `outputs/m3_mtp_c5_10ep_s0/mtp_final.pt` (`1106480`, `4m 27s`, `ExitCode 0:0`) lifted **Token-MTP `c=5` (`10 ep, s0`)** from corrupted batched `24.87%` → **`40.79%` GSM8K Test** (`#L=5.71, KV=101.4 tok / 3245.1 KB`), **`56.67%` SVAMP**, **`9.10%` GSM-Hard**, **`96.11%` MultiArith**.
    - Added per-example `n_lat` slicing (`slice_fr_latents`) and `tf_comp` masking in Track-A external official-`CoLaR` probes (`eval_phase2_suite.py` for M2/M3 already sliced cleanly), `identical_tokens` suffix in probe cache key, `max_n_latent_forward` forwarding in `backfill_problem_decodability.py`, and Stage-1 `gate_passed` refresh in `refresh_affected_evals.py`.
  - **M3 GSM8K `10-epoch` (`Route B s0`, `CoLaR+CA s1`, `bs=1` `1105334`):**
    - **`Route B s0` (`1104714`, `15,070` upd, `272.1M` tok):** Ep 10 Val `48.00%`, **GSM8K Test `41.70%`** (`#L=6.50, KV=82.2 tok / 2630.2 KB`), `TF=89.83%`, `FR=45.89%`, **`StepFullDecod=31.11%`**, **`ProbAllSteps=16.76%`**, **`ValidStep=70.11%`**, **`SVAMP=59.00%`**, **`GSM-Hard=10.16%`**, **`MultiArith=97.22%`**.
    - **`CoLaR + CA s1` (`1105338`):** GSM8K Test **`39.58%`** (`#L=6.38`), `SVAMP=55.67%`, `GSM-Hard=9.10%`, `MultiArith=97.22%`.
    - **Synchronized `bs=1` (`1105334`, `n=200`):** `Route B s0` `311.7 ms/ex` (`#L=6.35, 2627.7 KB`) vs `CoLaR+CA s0` `307.2 ms` (`2622.2 KB`), `CoLaR c=5` `302.9 ms` (`2610.7 KB`), `CoLaR c=4` `324.6 ms` (`2641.4 KB`), `Token-MTP c=5` **`370.0 ms` (`3229.4 KB`)**.
  - **M3 Logic multi-seed updates (`1105351`, `1106171`, `1105319`):**
    - **ProntoQA `Route B` (`3 seeds s0..s2`):** **`99.92 ± 0.07%`** (`100.00, 99.88, 99.88`), `#L=14.47`, `TF=99.88%`, `FR=99.83%`, **`StepFullDecod=99.83%`**, **`ProbAllSteps=98.58 ± 0.38%`** (`98.50, 98.25, 99.00`), **`ValidStep=99.99%`**; **`CoLaR+CA` (`3 seeds`)**: `99.88 ± 0.00%`; **`CODI k=6` (`1105028`+`1105301`+`1105319`, `s0`)**: **`49.50%`** (`#L=6.00`, `FR=0.37%`, **`ProbAllSteps=0.00%`**, `ValidStep=50.29%`).
    - **ProsQA `Route B` (`2 seeds s0,s1`):** **`96.30 ± 1.27%`** (`97.20, 95.40`), **`ProbAllSteps=62.70%`**; **`CoLaR+CA` (`2 seeds s0,s2`):** **`95.20 ± 1.13%`** (`94.40, 96.00`).
- **2026-12-06**: **Eval/probe bug-fix refresh (`1105300`, `1105304`, `1105305`, `ExitCode 0:0`) + M3 ProntoQA/ProsQA (`n=800`/`n=500`, `15 ep`, `s0`) & Shortcut Audits Completed!**
  - **Refreshed M2 Unified 4L Probe (`n_lat`-sliced `fr_comp`, `3 seeds`):**
    - **`CoLaR + compute_aware 12/4` mean-pool:** Ceil `85.14 ± 0.00%`, `TF=69.34 ± 2.30%`, `FR=36.79 ± 0.68%`, **`StepFullDecod=11.36 ± 0.45%`**, **`ProbAllSteps=0.03 ± 0.04%`**, **`ValidStep=22.77 ± 0.99%`** (`tokens_seen=81,609,971`; down from padded `1.01%` — **`Route B` `13.62 ± 0.57%` is `>400×` higher on whole-trace decodability**).
    - **`CoLaR c=4` (`7-mod`):** Ceil `80.74 ± 0.00%`, `TF=60.73 ± 1.36%`, `FR=34.67 ± 0.17%`, **`StepFullDecod=10.68 ± 0.25%`**, **`ProbAllSteps=1.49 ± 0.31%`**, **`ValidStep=22.07 ± 0.45%`**.
    - **`CoLaR c=5` (`7-mod`):** Ceil `73.93 ± 0.00%`, `TF=49.62 ± 0.80%`, `FR=31.36 ± 0.41%`, **`StepFullDecod=10.76 ± 0.18%`**, **`ProbAllSteps=0.99 ± 0.08%`**, **`ValidStep=21.60 ± 0.44%`**.
  - **M3 Non-Math Shortcut Audits (`test`):** Both **`PASS (Shortcut-Free)`** — ProntoQA (`n=800`): majority `50.50%`, neg-cue `53.50%`, pred-mention `50.50%` (`gap=+3.50 pp`); ProsQA (`n=500`): 1st/2nd cand `52.00%/48.00%`, mention-freq `33.80%` (`gap=+2.00 pp`).
  - **M3 ProntoQA (`n=800`, `15 ep`, `s0`) & ProsQA (`n=500`, `15 ep`, `s0`) Completed Runs:**
    - **ProntoQA:** Stage-1 `Route B` & `Route A′` both `100.00%` Dev/Test StepExact (`100.00%` ValidStep). Stage-2 **`Route B`: `100.00%` E2E Ans** (`#L=14.48`, `KV=7337.3 KB / 229.3 tok`, `Lat=157.5 ms/ex`, `TF=99.86%`, `FR=99.85%`, **`StepFullDecod=99.85%`**, **`ProbAllSteps=98.50%`**, **`ValidStep=99.99%`**); **`Route A′`: `100.00%`** (`#L=16.54`, `StepFullDecod=99.74%`, `ProbAllSteps=97.25%`, `ValidStep=99.99%`); **`CoLaR + CA`: `99.88%`** (`#L=14.47`, `KV=7337.0 KB / 229.3 tok`, `bs=1` `584.6 ms/ex`, 4L probe `StepFull=77.62%`, **`ProbAllSteps=15.38%`**, `ValidStep=94.94%`); **`CoLaR c=5`: `98.38%`** (`#L=16.96`, `KV=7417.0 KB / 231.8 tok`, `bs=1` `656.4 ms/ex`, 4L probe `StepFull=89.33%`, **`ProbAllSteps=11.75%`**, `ValidStep=89.96%`).
    - **ProsQA:** Stage-1 `Route B` & `Route A′` both `100.00%` Dev/Test StepExact (`100.00%` ValidStep). Stage-2 **`Route B`: `97.20%` E2E Ans** (`#L=8.32`, `KV=11111.1 KB / 347.2 tok`, `Lat=195.9 ms/ex`, `TF=89.01%`, `FR=73.08%`, **`StepFullDecod=72.55%`**, **`ProbAllSteps=62.60%`**, **`ValidStep=99.42%`**); **`Route A′`: `95.60%`** (`#L=7.26`, `StepFullDecod=70.02%`, `ProbAllSteps=60.20%`, `ValidStep=99.60%`); **`CoLaR + CA`: `94.40%`** (`#L=8.64`, `KV=11116.7 KB / 347.4 tok`, `bs=1` `646.0 ms/ex`, 4L probe `StepFull=66.47%`, **`ProbAllSteps=2.80%`**, `ValidStep=91.91%`); **`CoLaR c=5`: `94.00%`** (`#L=7.30`, `KV=11077.9 KB / 346.2 tok`, `bs=1` `595.8 ms/ex`, 4L probe `StepFull=57.54%`, **`ProbAllSteps=1.60%`**, `ValidStep=82.66%`).
  - **M3 GSM8K `10-epoch` Baselines (`seed=0`):**
    - **`m3_cot_10ep_s0` (`1104969` + `1105333`, `15,070` upd, `284.7M` tok):** **`56.86%` GSM8K Test** (`61.20%` Val, Step Exact `52.91%`, Arith Consist `95.69%`), `SVAMP=65.33%`, `GSM-Hard=14.71%`, `MultiArith=98.89%`, `bs=1` `837.7 ms/ex`, `KV=2999.7 KB`. (`phase1a_cot_s0.txt` preserved cleanly at `Updates: 4521`, `58.76%` via `1105303`.)
    - **`m3_nocot_10ep_s0` (`1104970` + `1105332`, `15,070` upd, `205.6M` tok):** **`28.28%` GSM8K Test** (`27.60%` Val), `SVAMP=42.33%`, `GSM-Hard=6.29%`, `MultiArith=62.22%`, `bs=1` `125.1 ms/ex` (`KV=2177.9 KB`). (`outputs/phase1a_no_cot_s0.txt` preserved cleanly at `Updates: 4521`, `26.69%` via `1105302`.)
- **2026-12-05 (14:48)**: **Complete 3-seed Step 1 confirmation finished (`Route B s1` `1095876`, `CoLaR + CA s1` `1104546`, `bs=1` `1099095`, `RB s1/s2 ProbAllSteps` `1100496`, `CA probe` `1099419`), plus `CODI 3ep` Ep 1 Val (`17.60%`)!**
  - **Route B (`compute_aware 12/4`, 3 seeds `s0..s2`):** **`35.76 ± 0.39%`** GSM8K Test (`36.09, 35.33, 35.86`; Val `42.27 ± 0.31%`), `#L=6.43 ± 0.08`, `TF=87.93 ± 1.14%`, `FR=43.69 ± 0.66%`, **`StepFullDecod=27.92 ± 0.67%`**, **`ProbAllSteps=13.62 ± 0.57%`** (`13.65, 13.04, 14.18`), **`ValidStep=58.71 ± 1.16%`**, SVAMP `53.89 ± 2.01%`, GSM-Hard `8.11 ± 0.13%`, MultiArith `92.41 ± 0.32%`, `bs=1` `314.2 ms/ex` (`324.0, 309.8, 308.9`).
  - **CoLaR + `compute_aware 12/4` mean-pool (`3 seeds s0..s2`):** **`33.28 ± 1.34%`** GSM8K Test (`33.51, 31.84, 34.50`; Val `39.07 ± 0.61%`), `#L=6.18 ± 0.07`, 4L Probe Ceil `85.14%` / `TF=69.34 ± 2.30%` / `FR=35.94 ± 1.05%`, **`StepFullDecod=10.73 ± 0.78%`**, **`ProbAllSteps=1.01 ± 0.12%`**, **`ValidStep=21.68 ± 1.65%`**, SVAMP `53.67 ± 2.31%`, GSM-Hard `7.40 ± 0.39%`, MultiArith `92.41 ± 1.16%`. (`bs=1 s0`: `304.3 ms/ex` on `1g.10gb`).
  - **Step 1 -> Step 2 Gate Verdict:** Route B beats **`CoLaR c=5` (`25.73 ± 0.44%`) by `+10.03` pts** (passing the MD plan's `>= +8–10 pts` vs `c=5` bar), and beats **stricter `CoLaR c=4` (`27.80 ± 0.57%`, `#L=7.16`) by `+7.96` pts** — tripping the automated `0.08` (`+8.00` pt) script guard by `0.04` pts (`~0.5` test example on `s1`), so gated Step 2 jobs (`m3_*`) self-aborted cleanly without wasting GPU hours pending user/Yingheng decision.
  - **CODI `k=6` 3-epoch (`1099422 -> 1099423`, V100):** Epoch 1 Val (`n=500`) = **`17.60%`** (`#L=6.00`, `KV=2536.7 KB`); Epoch 2 running cleanly at `1650/4521` (`loss=1.7652`).
- **2026-12-05 (03:15)**: **`1099377` (`CoLaR + compute_aware 12/4` mean-pool `s2`) COMPLETED (`ExitCode 0:0`, `12:54:04`) at `34.50%` GSM8K Test (`39.60%` Val, `#L=6.25`, `SVAMP=55.00%`, `GSM-Hard=7.51%`, `MultiArith=91.11%`)!**
  - Queued safety auto-resume slice `1104546` (`m2_colar_ca_s1_r`, `afterany:1099376`) for `s1` (`4000/4521` with `~1.5h` left in `16h` limit, `resume_latest.pt` saved at Ep 2) and updated `1099419` (`m2_ca_probe`) to `afterok:1104546,1099377`. `Route B s1` (`1095876`) is at `4300/4521` (~`1h` left).
- **2026-12-04 (22:26)**: **`1095877` (`Route B Stage-2 s2`) COMPLETED (`ExitCode 0:0`, `19:49:55`) at `35.86%` GSM8K Test (`42.20%` Val, `#L=6.47`, `TF=88.89%`, `FR=44.43%`, `StepFullDecod=28.68%`, `ValidStep=59.78%`, `SVAMP=53.67%`, `GSM-Hard=8.04%`, `MultiArith=92.22%`)!**
  - `Route B (s0, s2)` averages **`35.98%`**, meaning `s1` (`1095876`, Ep 2 Val `39.20%`, at `3100/4521`) only needs `>= 35.45%` tonight (`~03:00–03:30 EST`) to clear the strict 3-seed `+8.00` pt Step 1 gate (`35.80%` over `CoLaR c=4` `27.80 ± 0.57%`).
- **2026-12-04 (20:35)**: **Per-problem all-steps decodability (`ProbAllSteps` / `problem_full_step_decodability`) backfill (`1100495`, `ExitCode 0:0`, `15:44`) completed — `Route B` achieves `13.65%` exact whole-trace decodability vs `0.91%–1.95%` (`~7×–15×` higher than every CoLaR baseline)!**
  - `Route B s0`: `StepFullDecod = 27.67%`, **`ProbAllSteps = 13.65%`** (`ProbVal = 26.46%`), `ValidStep = 57.48%`.
  - `Route A′ s0`: `StepFullDecod = 20.74%`, **`ProbAllSteps = 6.90%`** (`ProbVal = 13.87%`), `ValidStep = 45.03%`.
  - `CoLaR + compute_aware 12/4` mean-pool (`s0`): `StepFullDecod = 11.19%`, **`ProbAllSteps = 0.91%`** (`ProbVal = 8.64%`), `ValidStep = 22.69%`.
  - `CoLaR c=5` (`3 seeds`): `StepFullDecod = 10.92 ± 0.21%`, **`ProbAllSteps = 1.95 ± 0.70%`** (`2.73, 1.74, 1.36`), `ProbVal = 10.36 ± 1.82%`.
  - `CoLaR c=4` (`3 seeds`): `StepFullDecod = 10.80 ± 0.14%`, **`ProbAllSteps = 1.26 ± 0.81%`** (`0.76, 2.20, 0.83`), `ProbVal = 6.39 ± 2.67%`.
  - Live training updates: `Route B s2` (`1095877`) at `4250/4521` (Ep 2 Val `39.60%`), `Route B s1` (`1095876`) at `2600/4521`, `CoLaR + CA s2` (`1099377`) Ep 2 Val `34.00%` (`3000/4521`), `CODI 3ep` (`1099422`) at `400/4521` (`loss=2.3461`, zero NaNs).
- **2026-12-04 (13:42)**: **`1099411` (`m2_c4_c5_probe`) completed (`ExitCode 0:0`, `6m 22s`)**, locking 3-seed unified 4L probe decodability (`Recon Ceil / TF / FR / FullStepDecod / ValidStep`) for both `CoLaR c=4` and `CoLaR c=5` (`7-mod`), and moved stalled `a100:1` M3 pilots (`m3_rb_10ep`, `m3_col7_10ep`) onto idle V100s (`1099402->1099406`, `1099407->1099410`):
  - **`CoLaR c=4` (`3 seeds s0..s2`):** Ceil `80.75 ± 0.01%`, TF `60.66 ± 1.24%`, FR `34.66 ± 0.35%`, **`FullStepDecod 10.80 ± 0.14%`**, **`ValidStep 21.27 ± 1.01%`**, `StepVal 30.90 ± 0.19%`.
  - **`CoLaR c=5` (`3 seeds s0..s2`):** Ceil `73.93 ± 0.00%`, TF `49.60 ± 0.81%`, FR `31.38 ± 0.18%`, **`FullStepDecod 10.97 ± 0.15%`**, **`ValidStep 24.45 ± 1.05%`**, `StepVal 27.97 ± 0.35%`.
- **2026-12-04 (13:28)**: **`CoLaR c=4` (`s1`, `s2` — `1099050`, `1099051`) completed (`ExitCode 0:0`), locking the 3-seed `c=4` latent-parity baseline at `27.80 ± 0.57%` (`27.14, 28.13, 28.13`, `#L=7.16 ± 0.28`)!**
  - Val: `30.80 ± 1.31%` (`29.40, 32.00, 31.00`), SVAMP `47.67 ± 3.28%`, GSM-Hard `6.29 ± 0.08%`, MultiArith `90.37 ± 0.85%`. Even with more latents (`7.16 vs 6.48`), `CoLaR c=4` sits `+8.29` pts behind `Route B s0` (`36.09%`); `Route B s1/s2` (`1095876`, `1095877`) remain running (`1095877` at `2800/4521`, Ep 1 Val `34.40%`).
- **2026-12-04 (12:48)**: **Route B Stage-1 `s1` (`1095874`) completed (`ExitCode 0:0`, triggering Stage-2 `s1` `1095876`)**, and additional unblocked/gated optional runs queued (`QOS=normal`):
  - **Route B Stage-1 `s1` (`1095874`):** PASSED (`100.00%` Dev / `99.80%` Test Step Exact, `93.20%` Dev / `91.51%` Test fallback Ans, `#L=6.50`), triggering `1095876` (`m2_rb_g_s1` on `c0020 3g.40gb`).
  - **Optional / unblocked queue (`QOS=normal`):** `CoLaR + compute_aware 12/4` mean-pool `s1, s2` (`1099376, 1099377`, V100) for 3-seed table completion; matched 3-epoch `CODI k=6 (s0)` (`1099380->1099382`, `2g.20gb`, 3x1-epoch slices); gated 10-epoch `CoLaR c=4` (`1099383->1099386`, V100) and gated M3 `ProsQA`/`ProntoQA` (`1099387->1099394`, V100/`2g.20gb` after shortcut-audit PASS) behind Step 1 `afterok`.
- **2026-12-04 (12:37)**: **Step 1 confirmation controls `CoLaR c=4 (s0)`, `CoLaR + compute_aware 12/4 mean-pool (s0)`, and `Route B Stage-1 (s2)` completed (`ExitCode 0:0`)!**
  - **`CoLaR c=4` (`s0`, 7-mod, `#L=6.87` — stricter `#L` parity control):** **`27.14%`** GSM8K Test (`29.40%` Val), SVAMP `48.67%`, GSM-Hard `6.37%`, MultiArith `90.56%`, `bs=1` `334.9 ms/ex` (`KV=2639.7 KB / 82.5 tok`), 4L Probe Ceil `80.75%` / TF `62.07%` / FR `34.26%` (`FullStepDecod=10.70%`, `ValidStep=20.75%`). Route B `s0` (`36.09%`, `#L=6.48`) leads by **`+8.95` pts** with *fewer* latents and faster `bs=1` latency (`324.0 vs 334.9 ms/ex`).
  - **`CoLaR + compute_aware 12/4` mean-pooling (`s0`, 7-mod, `#L=6.18` — chunking attribution):** **`33.51%`** GSM8K Test (`38.40%` Val), SVAMP `55.00%`, GSM-Hard `7.73%`, MultiArith `93.33%`, `bs=1` `308.2 ms/ex` (`KV=2615.8 KB / 81.7 tok`), 4L Probe Ceil `85.14%` / TF `69.89%` / FR `36.82%` (`FullStepDecod=11.19%`, `ValidStep=22.80%`). Isolates chunking (`+8.04` pts over `CoLaR c=5 s0`) vs. the learned Stage-1 codec (`+2.58` pts E2E to `36.09%`, `+16.78` pts TF, `+6.34` pts FR, and **`~2.5×` higher `FullStepDecod` `27.67%` vs `11.19%` and `ValidStep` `57.66%` vs `22.80%`**).
  - **Route B Stage-1 `s2` (`1095875`):** PASSED (`100.00%` Dev / `99.88%` Test Step Exact, `#L=6.50`), triggering Stage-2 `s2` (`1095877`).
- **2026-12-03 (23:29)**: **Unified 4-layer tied-embedding probe decodability for 7-mod `CoLaR c=5` (`s0`, `1099052`) completed (`ExitCode 0:0`)**, and Step 1 confirmation / CODI reproduction wired:
  - `m2_colar_7mod_c5_s0` (`n=1,319`, `probe_fixed_c5_cp6.pt`): Recon Ceil `73.93%` (`FullStepDecod=41.38%`, `ValidStep=49.20%`), TF Step `49.08%` (`FullStepDecod=14.69%`, `ValidStep=21.76%`), FR Step `31.18%` (**`FullStepDecod=10.86%`, `ValidStep=24.45%`**) — Route B `s0` achieves >2.5x `FullStepDecod` (`27.67%` vs `10.86%`) and >2.3x `ValidStep` (`57.66%` vs `24.45%`).
  - Launched remaining Yingheng Step 1 controls (`--qos=high`, 3 ep, 7-mod LoRA): `CoLaR c=4` (`s0, s1, s2`), `CoLaR + compute_aware 12/4` mean-pooling (`colar_compute_aware`, `s0`), alongside Route B `s1, s2`. Implemented `CODI` (`dlm/models/codi.py`, `dlm/train/train_codi.py`) for Step 2.
- **2026-12-03 (08:26)**: **All 5 M2 Stage-2 exploration runs (`s0`) + 3-seed matched 7-mod `CoLaR c=5` (`1095065_0..2`) completed (`ExitCode 0:0`)!**
  - **7-mod `CoLaR c=5` (`1095065_0..2`):** **`25.73 ± 0.44%`** GSM8K Test (`25.47%, 25.47%, 26.23%`, `#L=5.82`), SVAMP `45.89 ± 0.69%`, GSM-Hard `5.59 ± 0.50%`, MultiArith `82.41 ± 1.16%`, `bs=1` KV `2602.8 KB` (`81.3` tok), Lat `303.7 ms/ex` — matching 7 LoRA targets (`q,k,v,o,gate,up,down`) lifts 3-ep `CoLaR c=5` from `14.23%` (2-mod) to `25.73%`.
  - **Route A (`residual_colar`, `λ=0.02, 0.10, 0.50`, `s0`):** `23.65%`, `24.41%`, `22.52%` Test E2E (`#L=5.61–5.66`, SVAMP `39.0–41.7%`) — all slightly below matched `CoLaR c=5` (`25.47%`), ruling out `A + B`.
  - **Route A′ (`chunk_local R=5`, `s0`):** `29.04%` Test E2E (`#L=5.69`, `TF=58.43%`, `FR=35.34%`, `FullStepDecod=20.83%`, SVAMP `47.67%`, GSM-Hard `6.97%`, MultiArith `87.22%`) — `+3.57` pts over CoLaR `s0`.
  - **Route B (`compute_aware 12/4`, `1095049`, `s0`):** **`36.09%` Test E2E** (`#L=6.48`, `TF=86.67%`, `FR=43.16%`, `FullStepDecod=27.67%`, `ValidStep=57.66%`, SVAMP **`56.00%`**, GSM-Hard **`8.26%`**, MultiArith **`92.22%`**) — **`+10.62` pts** above CoLaR `s0` (`+10.36` pts above 3-seed CoLaR), clearing the M2 `+8–10` pt selection gate and triggering `s1, s2` confirmation (`1095850–1095853`).
- **2026-12-02 (15:41)**: `m2_route_a_c1` task 0 (`λ=0.02`, `s0`, V100) **PASSED** Stage 1 (`18h 40m`, `ExitCode 0:0`): **`99.90%` Dev / `99.92%` Test Step Exact** (`99.86%` full-step decodability, `#L_gold=5.39`, `res_ratio=0.186`). All 5 M2 Stage-1 codecs have now passed `>= 95%`, and dependent Stage 2 `m2_ra_l002` (`1095050`, V100) started cleanly. Early Epoch 1 Val (`n=500`) on `m2_gen_r5` (`1095013`, Route A′ `R=5`): `22.40%` E2E Ans / `30.31%` CodecStep (`#L=5.54`).
- **2026-12-02 (afternoon+)**: `m2_route_a_c1` task 2 (`λ=0.50`, `s0`, V100) **PASSED** (`16h 51m`, `ExitCode 0:0`): **`99.64%` Dev / `99.54%` Test Step Exact** (`98.97%` full-step decodability, `#L_gold=5.39`, **`res_ratio=0.083`**). `m2_route_b_c1` (`compute_aware 12/4`, `s0`, `2g.20gb`) **PASSED** (`16h 46m`, `ExitCode 0:0`): **`100.00%` Dev / `99.87%` Test Step Exact** (`99.30%` full-step decodability, `#L_gold=6.50`). Stage 2 launched for Route A′ (`m2_gen_r5`, `1095013`) and Route A `λ=0.10` (`m2_ra_l01`, `1095040`).
- **2026-12-02 (afternoon)**: `m2_route_a_c1` task 1 (`λ=0.10`, `s0`, V100) **PASSED** Stage 1 (`16h 26m`, `ExitCode 0:0`): **`99.87%` Dev Step Exact** (`93.00%` step-fallback Ans) / **`99.89%` Test Step Exact** (`99.72%` full-step string decodability, `#L_gold=5.39`, `res_ratio=0.177`). `λ=0.50` (`4400/4518`) and Route B (`4400/4518`) are ~`26m` from completion.
- **2026-12-02**: `m1_cq_colar` (`1090179`, `causal_with_question=True`, `R=1`, `s0`) completed (`16h 43m`, `ExitCode 0:0`): Val E2E `53.60%` (`51.70%` CodecStep, `#L=25.08`); GSM8K-Aug Test **`47.84%` E2E** (`88.73%` TF Step, `51.29%` FR Step, `#L=25.81`, `KV=101.5 tok / 3248.2 KB`, `Lat=168.5 ms/ex`); OOD SVAMP `59.00%`, GSM-Hard `11.75%`, MultiArith `96.11%`. `m2_codec_r5` (`1093744`, Route A′ `chunk_local R=5`, `s0`) **PASSED** (`15h 10m`, `ExitCode 0:0`): **`99.83%` Dev Step Exact (`99.60%` Ans)** / **`99.66%` Test Step Exact (`99.17%` Ans)**.
- **2026-12-01 (morning)**: `m1_cq_codec` (`1090178`, `causal_with_question=True`, `R=1`, V100) completed (`16h 57m`, `ExitCode 0:0`). Dev ceiling **`100.00%` step exact / `100.00%` answer** (`gate_passed=True`); Test ceiling **`99.97%` step exact (`1318/1319`) / `100.00%` answer**. Dependent Stage 2 `m1_cq_colar` (`1090179`, `3g.40gb`) started automatically (`loss=0.3100` at update `300/4521`).
- **2026-12-01**: `m1_flow_r1` (`1087304`) completed (`11h 53m`, `ExitCode 0:0`). Over the exact same chunk-local `R=1` codec (`local_codec_r1_s0`), Flow-AR reached `99.70%` first-emission (`z_0`), `TF Step=63.04%` (`TF Ans=78.70%`), and **`FR Ans=8.79%` / `FR Step=21.54%`** (vs `4.70%` / `14.66%` on causal codec, and vs `47.46%` E2E / `49.80%` FR Step for `m1_colar_r1`). Note: `evaluate_generator` uses un-sliced padded `out_len` (`#L=52.84`) with no dynamic `###` stop.
- **2026-11-30**: `m1_colar_r1` (`1087063`) completed (`15h 06m`, `ExitCode 0:0`). Validation reached `53.60%` E2E (`51.97%` CodecStep); GSM8K-Aug Test reached `47.46%` E2E (`49.80%` FR Step, `85.46%` TF Step) vs `4.70%` in Phase 1b and `45.12%` for 50-epoch CoLaR `c=1`. OOD: SVAMP `61.33%`, GSM-Hard `10.69%`, MultiArith `95.56%`.
- **2026-11-29 (night)**: `ta_c1_idtok` (`1087305_0`) completed (`26.84%` at `c=2, s0`), finalizing **100% of Track A** (`3/3` seeds at `c=2` and `c=3` with identical token content). `m1_colar_r1` (`1087063`) at update `2100/4521` (`loss=0.1888`).
- **2026-11-29 (evening)**: `m1_codec_r1` (`1087062`) PASSED (`99.85%` dev / `99.95%` test step exact); `m1_colar_r1` (`1087063`) reached `48.40%` E2E Ans Acc at Epoch 1 validation (`update 1507`); `ta_c1_idtok` (`1087305_1..9`) completed `c=3` (3/3 seeds) and `c=2` (`colar_c1` 3/3 seeds, `colar` 2/3 seeds; `s0` at `4400/4521`).
- **2026-11-29**: Track A unified CoLaR probe (`c in {1,2,3,5}`), Track A GSM8K-Aug / C1 / LoRA data audit, and Track A C3a mechanism controls on BBH R32K8 (`ar_bighead` and `ar_2pass`, 3 training seeds each) completed. Queued M1 (`m1_codec_r1` -> `m1_colar_r1` + `m1_flow_r1`) and Track A low-priority C1 identical-token 3-seed check at `c=2,3`.

---

## Tables

### 1. Track A — Unified CoLaR Probe (Official 50-Epoch `colar_best.ckpt`, GSM8K-Aug Test `n=1,319`)
Architecture: 4-layer `CoLaRProbeDecoder` (`d_probe=512`, frozen tied LLM embeddings, newline-joined steps, `4,000` steps). Ceilings reported as probe lower bounds.

| Compression $c$ | Recon Lower Bound | Teacher-Forced Step | Free-Running Step | Ratio (FR / Recon) | Drop (Recon / Gen) |
| :-: | :-: | :-: | :-: | :-: | :-: |
| 1 | 97.17% | 82.66% | 46.83% | 0.482 | 2.83% / 50.34% |
| 2 | 90.70% | 74.83% | 42.17% | 0.465 | 9.30% / 48.53% |
| 3 | 86.42% | 65.64% | 37.73% | 0.437 | 13.58% / 48.69% |
| 5 | 75.53% | 51.68% | 32.80% | 0.434 | 24.47% / 42.73% |

*(Resolves Gate A `59.0%` vs Gate B `73.9%` at $c=5$: the weaker 3-layer untied-head Gate A probe underestimated the lower bound.)*

### 2. Track A — C3a Mechanism Controls (BBH R32K8, 25k steps, `n=2048 x 3 eval x 3 train seeds`)
All spreads are training-seed standard deviations (`±`).

| System | Params | Depth 1 | Depth 2 | Depth 4 | Depth 8 |
| :--- | :-: | :-: | :-: | :-: | :-: |
| Baseline AR (`MARHead(4,3)`) | 12.63M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.79 ± 0.17% | 2.10 ± 0.55% (`2.25, 1.37, 2.69`) |
| AR + Larger Head (`MARHead(6,5)`) | 20.50M | 99.82 ± 0.12% | 99.97 ± 0.01% | 78.78 ± 4.73% | 2.62 ± 0.41% |
| AR + 2nd Backbone Pass/Latent (`--two-pass`) | 12.69M | 100.00 ± 0.00% | 100.00 ± 0.00% | 99.71 ± 0.17% | 1.94 ± 0.24% |
| C3a (`ConceptARRefinement`, `T=1`) | 15.06M | — | — | 98.18 ± 2.56% | 61.22 ± 12.24% (`44.60, 65.32, 73.73`) |
| C3a (`ConceptARRefinement`, `T=4`) | 15.06M | — | — | 99.02 ± 1.34% | 80.83 ± 11.14% (`65.62, 84.90, 91.98`) |

### 3. Track A — Data & LoRA Audit Summary
- **Step count (`51,879`):** `gsm8k-aug` `train[:5000]` has `12,968` steps (`2.59` steps/trace); `test` (`n=1,319`) has `4,282` steps (`3.25` steps/trace). `train[:20000]` has `51,875` steps, matching the prior `n_steps=51879` log.
- **C1 `#L` and token content:** On test (`n=1,319`), C1 has **more** gold chunks (`9.97 vs 8.63` at `c'=3`; `6.47 vs 5.39` at `c'=6`) and identical token counts (`24.93` tokens/trace, `4,282` `<<>>` pairs); fewer inference latents come from baseline CoLaR over-generating before `###`. BPE merges `>>\n` into `'>>\n'` under `\n`-joining (`6.3%` exact ID match vs per-step C1).
- **LoRA targets:** Phase 1a, Phase 1b, and M1 target 7 modules (`q,k,v,o,gate,up,down`); Phase 2a and Phase 2c target 2 modules (`q_proj, v_proj`).

---

### 4. Track A — C1 3-Seed Identical-Token Check at `c=2` and `c=3` (Gate B, GSM8K-Aug Test `n=1,319`)
All spreads are training-seed standard deviations (`±`). `colar` uses `--identical-tokens` so flat token IDs match `colar_c1` bit-for-bit.

| System | $c$ / $c'$ | Seeds | GSM8K E2E | `#L` | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `colar` (`--identical-tokens`) | 2 | 3 (`s0,s1,s2`) | 27.27 ± 0.66% (`26.84, 28.20, 26.76`) | 12.53 | 44.78% | 6.42% | 91.11% |
| `colar_c1` | 2 / 2 | 3 (`s0,s1,s2`) | 28.61 ± 0.66% (`29.49, 28.43, 27.90`) | 13.23 | 47.78% | 6.85% | 92.96% |
| `colar` (`--identical-tokens`) | 3 | 3 (`s0,s1,s2`) | 19.23 ± 0.31% (`19.48, 18.80, 19.41`) | 9.26 | 35.78% | 4.57% | 79.07% |
| `colar_c1` | 3 / 3 | 3 (`s0,s1,s2`) | 19.61 ± 1.02% (`20.85, 19.64, 18.35`) | 9.42 | 35.89% | 4.47% | 73.52% |

---

### 5. Track M — M1 Chunk-Local `R=1` Two-Stage Pipeline (Gate B, 3 epochs, `seed=0`)
| Stage / System | GSM8K Val E2E | GSM8K Test E2E | Recon Ceiling | TF Step | FR Step | `#L` | KV Cache | Lat (ms/ex) | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| Phase 1b (causal codec + Flow-AR, `s0`) | — | 4.70% | 99.29% | 58.35% | 14.66% | — | — | — | — | — | — |
| M1 Stage 1 (`local_codec_r1_s0`, chunk-local) | 100.00% (clean) | 100.00% (clean) | 99.85% dev / 99.95% test | — | — | — | — | — | — | — | — |
| M1 Flow-AR (`local_flow_gen_r1_s0`, Flow head)$^*$ | — | 8.79% (`3.49%` @1x) | 99.95% | 63.04% (`78.70%` Ans) | 21.54% (`7.64%` @1x) | 52.84 | — (`161.2` ctx) | 408.2 | — | — | — |
| **M1 Stage 2 (`local_colar_gen_r1_s0`, CoLaR head)** | **53.60%** | **47.46%** | 99.95% | **85.46%** | **49.80%** | 25.10 | 3225.4 KB (`100.8` tok) | 119.3 | **61.33%** | **10.69%** | **95.56%** |
| M1 Stage 1 (`causal_q_codec_r1_s0`, causal+Q) | 100.00% | 100.00% | 100.00% dev / 99.97% test | — | — | — | — | — | — | — | — |
| **M1 Stage 2 (`causal_q_colar_gen_r1_s0`, causal+Q)** | **53.60%** | **47.84%** | 99.97% | **88.73%** | **51.29%** | 25.81 | 3248.2 KB (`101.5` tok) | 168.5 | **59.00%** | **11.75%** | **96.11%** |
| M2 Route A′ Stage 1 (`local_codec_r5_s0`, `R=5`) | 99.60% | 99.17% | 99.83% dev / 99.66% test | — | — | — | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.02_s0`, `λ=0.02`) | 93.00%$^\dagger$ | 91.51%$^\dagger$ | **99.90% dev / 99.92% test** (`99.86%` full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.1_s0`, `λ=0.10`) | 93.00%$^\dagger$ | 91.43%$^\dagger$ | **99.87% dev / 99.89% test** (`99.72%` full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route A Stage 1 (`m2_res_colar_r5_lam0.5_s0`, `λ=0.50`) | 93.20%$^\dagger$ | 91.43%$^\dagger$ | **99.64% dev / 99.54% test** (`98.97%` full-step) | — | — | 5.39 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s0`, `12/4`) | 93.20%$^\dagger$ | 91.43%$^\dagger$ | **100.00% dev / 99.87% test** (`99.30%` full-step) | — | — | 6.50 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s1`, `12/4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **100.00% dev / 99.80% test** (`99.32%` full-step) | — | — | 6.50 (gold) | — | — | — | — | — |
| M2 Route B Stage 1 (`m2_compute_aware_b12_4_s2`, `12/4`) | 93.20%$^\dagger$ | 91.51%$^\dagger$ | **100.00% dev / 99.88% test** | — | — | 6.50 (gold) | — | — | — | — | — |

### 6. Track M — M2 Matched-Latent Stage-2 Comparison (`c ≈ 5`, Gate B 3 ep, 7-module LoRA `q,k,v,o,gate,up,down`)
| System | GSM8K Val E2E | GSM8K Test E2E | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache | Eval Speed / `bs=1` Lat | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoLaR c=5` (`7-mod`, 3 seeds `s0..s2`) | `28.67%` | **`25.73 ± 0.44%`** (`25.47, 25.47, 26.23`) | `73.93 ± 0.00%` (4L probe) | `49.62 ± 0.80%` | `31.36 ± 0.41%` | `10.76 ± 0.18%` / **`0.99 ± 0.08%`** / `21.60 ± 0.44%` | `5.82` | `2602.8 KB` (`81.3` tok) | `303.7 ms/ex` (`bs=1`) | `45.89 ± 0.69%` | `5.59 ± 0.50%` | `82.41 ± 1.16%` |
| `CoLaR c=4` (`7-mod`, 3 seeds `s0..s2`) | `30.80 ± 1.31%` | **`27.80 ± 0.57%`** (`27.14, 28.13, 28.13`) | `80.74 ± 0.00%` (4L probe) | `60.73 ± 1.36%` | `34.67 ± 0.17%` | `10.68 ± 0.25%` / **`1.49 ± 0.31%`** / `22.07 ± 0.45%` | `7.16 ± 0.28` | `2639.7 KB` (`82.5` tok, `s0`) | `334.9 ms/ex` (`bs=1, s0`) | `47.67 ± 3.28%` | `6.29 ± 0.08%` | `90.37 ± 0.85%` |
| `CoLaR + compute_aware 12/4` (`7-mod` mean-pool, 3 seeds `s0..s2`) | `39.07 ± 0.61%` | **`33.28 ± 1.34%`** (`33.51, 31.84, 34.50`) | `85.14 ± 0.00%` (4L probe) | `69.34 ± 2.30%` | `36.79 ± 0.68%` | `11.36 ± 0.45%` / **`0.03 ± 0.04%`** / `22.77 ± 0.99%` | `6.18 ± 0.07` | `2615.8 KB` (`81.7` tok, `s0`) | `304.3 ms/ex` (`1g.10gb, s0`) | `53.67 ± 2.31%` | `7.40 ± 0.39%` | `92.41 ± 1.16%` |
| Route A′ (`chunk_local R=5`, `s0`) | `32.40%` | `29.04%` | `99.66%` | `58.43%` | `35.34%` | `20.74%` / **`6.90%`** / `45.03%` | `5.69` | `2604.2 KB` (`81.4` tok) | `109.1 ms/ex` (`bs=32`+TF) | `47.67%` | `6.97%` | `87.22%` |
| Route A (`residual_colar λ=0.02`, `s0`) | `25.60%` | `23.65%` | `99.92%` | `56.96%` | `33.83%` | `12.24%` / `—` / `26.44%` | `5.61` | `2601.7 KB` (`81.3` tok) | `72.0 ms/ex` (`bs=32`+TF) | `39.00%` | `4.93%` | `81.67%` |
| Route A (`residual_colar λ=0.10`, `s0`) | `24.20%` | `24.41%` | `99.89%` | `56.85%` | `32.25%` | `12.63%` / `—` / `27.37%` | `5.66` | `2603.4 KB` (`81.4` tok) | `76.3 ms/ex` (`bs=32`+TF) | `40.00%` | `5.31%` | `82.22%` |
| Route A (`residual_colar λ=0.50`, `s0`) | `25.40%` | `22.52%` | `99.54%` | `52.98%` | `29.81%` | `9.34%` / `—` / `22.91%` | `5.64` | `2602.8 KB` (`81.3` tok) | `70.3 ms/ex` (`bs=32`+TF) | `41.67%` | `5.00%` | `85.00%` |
| **Route B (`compute_aware 12/4`, 3 seeds `s0..s2`)** | **`42.27 ± 0.31%`** | **`35.76 ± 0.39%`** (`36.09, 35.33, 35.86`) | **`99.85%`** (`99.80–99.88%`) | **`87.93 ± 1.14%`** | **`43.69 ± 0.66%`** | **`27.92 ± 0.67%` / `13.62 ± 0.57%` / `58.71 ± 1.16%`** | `6.43 ± 0.08` | `2628.0 KB` (`82.1` tok) | `314.2 ms/ex` (`bs=1` avg) | **`53.89 ± 2.01%`** | **`8.11 ± 0.13%`** | **`92.41 ± 0.32%`** |

*(FR errors on GSM8K Test: `local_colar_gen_r1_s0`: `{'none': 476, 'arithmetic_error': 299, 'wrong_operand': 509, 'malformed_step': 35}`; `causal_q_colar_gen_r1_s0`: `{'none': 486, 'arithmetic_error': 277, 'wrong_operand': 541, 'malformed_step': 15}`; `local_flow_gen_r1_s0`: `{'none': 108, 'arithmetic_error': 843, 'wrong_operand': 275, 'malformed_step': 93}`, `First-Err=0.40`, `z_0=99.70%`. $^*$Flow-AR rolls out fixed batch-padded `#L=52.84` without `###` stopping or PAD-tail slicing in `evaluate_generator`. $^\dagger$Stage-1 chunk-local codecs reconstruct `ex.steps` only without `#### ans`, so `Answer Acc` uses last-step fallback while `Step Exact` measures exact trace reconstruction; `res_ratio=0.177`.)*

---

### 7. Track M — M3 Non-Math Verification (`ProntoQA n=800` & `ProsQA n=500`, `15 epochs`, `seed=0`, 7-mod LoRA)
*(Both shortcut audits **PASSED** cleanly on official test splits: ProntoQA `max=53.50%`, `gap=+3.50 pp`; ProsQA `max=52.00%`, `gap=+2.00 pp`.)*

| Dataset | System | Test E2E Ans | Recon Ceiling | TF Step | FR Step | Decodability (`StepFull / ProbAllSteps / Valid`) | `#L` | KV Cache | Speed (Batch / `bs=1`) |
| :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| ProntoQA (`n=800`) | `CoLaR c=5` (`7-mod`) | `98.38%` | `100.00%` | `99.14%` | `89.33%` | `89.33%` / `11.75%` / `89.96%` | `16.96` | `7417.0 KB` (`231.8` tok) | `656.4 ms/ex` (`bs=1`) |
| ProntoQA (`n=800`) | `CoLaR + compute_aware 12/4` | `99.88%` | `73.57%` | `78.97%` | `77.63%` | `77.62%` / `15.38%` / `94.94%` | `14.47` | `7337.0 KB` (`229.3` tok) | `584.6 ms/ex` (`bs=1`) |
| ProntoQA (`n=800`) | `Route A′` (`chunk_local R=5`) | **`100.00%`** | `100.00%` | `99.99%` | `99.74%` | `99.74% / 97.25% / 99.99%` | `16.54` | `7403.3 KB` (`231.4` tok) | `164.7` / `633.9` ms/ex |
| ProntoQA (`n=800`) | `CODI` (`k=6`, `s0`) | `49.50%` | `—` | `—` | `0.37%` | `0.38%` / `0.00%` / `50.29%` | `6.00` | `6938.0 KB` | `—` |
| ProntoQA (`n=800`) | **Route B (`compute_aware 12/4`, 3 seeds `s0..s2`)** | **`99.92 ± 0.07%`** (`100.00, 99.88, 99.88`) | **`100.00%`** | **`99.88%`** | **`99.83%`** | **`99.83% / 98.58 ± 0.38% / 99.99%`** | `14.47` | `7337.2 KB` | `157.5–238.4` / `583.0` (`s0`) |
| ProsQA (`n=500`) | `CoLaR c=5` (`7-mod`) | `94.00%` | `97.54%` | `84.17%` | `58.95%` | `57.54%` / `1.60%` / `82.66%` | `7.30` | `11077.9 KB` (`346.2` tok) | `595.8 ms/ex` (`bs=1`) |
| ProsQA (`n=500`) | `CoLaR + compute_aware 12/4` (`s0,s2`) | `95.20 ± 1.13%` (`94.40, 96.00`) | `98.45%` (`s0`) | `94.64%` (`s0`) | `67.22%` (`s0`) | `66.47%` / `2.80%` / `91.91%` (`s0`) | `8.54` | `11116.7 KB` (`s0`) | `646.0 ms/ex` (`bs=1, s0`) |
| ProsQA (`n=500`) | `Route A′` (`chunk_local R=5`) | `95.60%` | `100.00%` | `87.82%` | `70.60%` | `70.02% / 60.20% / 99.60%` | `7.26` | `11077.3 KB` (`346.2` tok) | `178.0` / `600.7` ms/ex |
| ProsQA (`n=500`) | **Route B (`compute_aware 12/4`, `s0,s1`)** | **`96.30 ± 1.27%`** (`97.20, 95.40`) | **`100.00%`** | **`88.87%`** | **`72.65%`** | **`72.26% / 62.70% / 99.66%`** | `8.01` | `11101.0 KB` | `195.9–278.7` / `609.4` (`s0`) |

### 8. Track M — M3 GSM8K-Aug `10-Epoch` Scaling (Completed Cells, 7-mod LoRA)
| System | Seeds | GSM8K Test | `#L` | Probe `TF / FR` | `StepFullDecod / ProbAllSteps / ValidStep` | `bs=1` Lat / KV | SVAMP | GSM-Hard | MultiArith |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| `CoT SFT` | 1 (`s0`) | `56.86%` | — | — | — | `837.7 ms` / `2999.7 KB` | `65.33%` | `14.71%` | `98.89%` |
| **`Route B` (`CA 12/4`)** | 1 (`s0`) | **`41.70%`** | `6.50` | **`89.83% / 45.89%`** | **`31.11% / 16.76% / 70.11%`** | **`311.7 ms` / `2627.7 KB`** | **`59.00%`** | **`10.16%`** | **`97.22%`** |
| `Token-MTP c=5` (re-eval `1106480`) | 1 (`s0`) | `40.79%` | `5.71` | — | — | `370.0 ms` / `3229.4 KB` | `56.67%` | `9.10%` | `96.11%` |
| `CoLaR + CA 12/4` | 2 (`s0,s1`) | `39.99 ± 0.59%` (`40.41, 39.58`) | `6.33` | `75.45% / 42.90%` (`s0`) | `14.08% / 0.00% / 27.30%` (`s0`) | `307.2 ms` / `2622.2 KB` (`s0`) | `54.34%` | `8.98%` | `95.28%` |
| `CoLaR c=5` | 1 (`s0`) | `34.42%` | `5.88` | `54.04% / 36.08%` | `14.22% / 1.59% / 27.68%` | `302.9 ms` / `2610.7 KB` | `51.00%` | `8.04%` | `88.89%` |
| `CoLaR c=4` | 1 (`s0`) | `33.97%` | `6.80` | `63.88% / 38.51%` | `13.22% / 2.20% / 29.46%` | `324.6 ms` / `2641.4 KB` | `50.00%` | `7.81%` | `92.78%` |
| `No-CoT SFT` | 1 (`s0`) | `28.28%` | — | — | — | `125.1 ms` / `2177.9 KB` | `42.33%` | `6.29%` | `62.22%` |

---

## Claim Ledger
- **M3 Non-Math Verification (`ProntoQA n=800`, `ProsQA n=500`, `15 ep`, `s0`, shortcut audits `PASS`):** Even where mean-pooling `CoLaR + CA` nearly matches accuracy (`99.88%` ProntoQA, `94.40%` ProsQA), **`Route B` (`100.00%` ProntoQA, `97.20%` ProsQA) delivers `~6.4×` higher whole-trace decodability on ProntoQA (`98.50%` vs `15.38%` `ProbAllSteps`) and `~22×` higher on ProsQA (`62.60%` vs `2.80%` `ProbAllSteps`)** at matched KV cache size (`7337 KB` ProntoQA; `11111 KB` ProsQA).
- **M2 matched-latent selection & Step 1 3-seed confirmation (`c ≈ 5`, 7-mod LoRA):** Matching M2's 7 LoRA targets raises 3-epoch `CoLaR c=5` to **`25.73 ± 0.44%`** (`#L=5.82`), and `CoLaR c=4` to **`27.80 ± 0.57%`** (`#L=7.16`). Against these 3-seed baselines, **Route B (`compute_aware 12/4`, 3 seeds) reaches `35.76 ± 0.39%` (`#L=6.43`, Val `42.27 ± 0.31%`, `TF=87.93%`, `FR=43.69%`, `StepFullDecod=27.92 ± 0.67%`, `ProbAllSteps=13.62 ± 0.57%`, `ValidStep=58.71 ± 1.16%`)** — beating **`CoLaR c=5` by `+10.03` pts**, **stricter `CoLaR c=4` by `+7.96` pts**, and **`CoLaR + compute_aware` mean-pooling (`33.28 ± 1.34%`, `#L=6.18`, `ProbAllSteps=0.03 ± 0.04%`) by `+2.48` pts E2E and `>400×` on exact whole-trace decodability** (`SVAMP 53.89%`, `GSM-Hard 8.11%`, `MultiArith 92.41%`).
- **M1 pipeline fix (`R=1`):** Over the same chunk-local codec (`99.95%` test step recon), Flow-AR improves only modestly over the causal codec (`4.70% -> 8.79%` Ans, `14.66% -> 21.54%` FR Step) despite `99.70%` `z_0` accuracy and `78.70%` TF Ans, whereas switching to the CoLaR-recipe generator (`local_colar_gen_r1_s0`) reaches **`47.46%` Test E2E / `53.60%` Val E2E / `49.80%` FR Step** (`+42.8` pts over Phase 1b, beating 50-epoch CoLaR `c=1` `45.12%`). The optional `causal_with_question` codec (`causal_q_colar_gen_r1_s0`) finishes almost identical to strict `chunk_local` on E2E (**`47.84%` Test / `53.60%` Val**) with slightly higher TF/FR Step (`88.73% / 51.29%`) at higher latency (`168.5` vs `119.3 ms/ex`). Thus both non-future-leaking latents and CoLaR's CE+stopping generator objective matter, with the generator recipe driving most of the Stage-2 rollout fix.
- **C3a gain mechanism (synthetic BBH R32K8):** C3a's Depth-8 gain (`61.22%` at `T=1`) comes from its `x0`-denoising / DiT `adaLN` parameterization, not extra head capacity (`2.62%`) or a 2nd causal backbone pass (`1.94%`).
- **C1 at `c=2, 3` with identical token content:** Once `\n`-merge differences are removed, C1 matches baseline CoLaR within noise at `c=3` (`19.61 ± 1.02%` vs `19.23 ± 0.31%`, `#L = 9.42` vs `9.26`) and gains only `+1.34` pts at `c=2` (`28.61 ± 0.66%` vs `27.27 ± 0.66%`) at slightly higher latent count (`13.23` vs `12.53`).
- **Probe lower bound at $c=5$:** Under one unified 4-layer tied-embedding probe, CoLaR $c=5$ retains `>= 75.53%` step-exact information (matching Gate B's `73.9%`), and `FR / Recon` stays `~0.43–0.48` across $c \in \{1,2,3,5\}$.
