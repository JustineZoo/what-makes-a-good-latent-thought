# Offline provenance review

The [ledger](../results_log.md#dataset-and-selection-evidence) covers data identity, printed training history and scoring limitations. The [record](../configs/offline_provenance.json) binds the reviewed code, raw files and comparison results. Indices start at zero. These checks leave the original data, outputs and model weights intact.

## Split reproduction

The [Coconut instructions](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/README.md#L127-L157) point to [ProntoQA](https://github.com/asaparov/prontoqa/tree/f0145b867b3c106285ec9ea1941a3f6eb7c6162d). The newer checkout at `0a6412b6fddf46324a1cb96e066dd7b3d89b87d6` differs from that revision only in its README. Use the pinned revision for reproduction.

The project varies the upstream generation command by using four seeded shards. From a fresh temporary checkout of the pinned generator, run the following on a local CPU. Each invocation writes a new JSON file. The generator prints repeated ontology retry warnings. The file hashes and final sequence determine the comparison.

```bash
export PYTHONHASHSEED=0
for seed in 101 102 103 104
do
    python run_experiment.py --model-name json --model-size dummy --ordering random \
        --num-trials 2600 --few-shot-examples 0 --ontology fictional \
        --min-hops 5 --max-hops 5 --hops-skip 1 --seed "$seed"
done
```

All four regenerated files matched the saved shards byte for byte. Concatenate their values in seed order and JSON insertion order, keep the first 10,000 of 10,400 unique questions, and renumber from `example1`. Save the object to `data/5hop_0shot_random.json` in the temporary directory. Running [Coconut preprocessing](https://github.com/facebookresearch/coconut/blob/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/preprocessing/prontoqa.py#L9-L24) produced byte-identical training, validation and test files. It joins the question and query and pairs consecutive proof sentences. Each of the 10,000 records has eleven sentences in six groups. Preserve those distinct denominators. ProsQA matches [Coconut data](https://github.com/facebookresearch/coconut/tree/27273cb8cca4bb763c041a63b036d0c3b7cbbb48/data) but fails the independent shortcut screen.

The [math loader](../dlm/data/ood_math.py#L14-L30) uses the official SVAMP test partition. Its prompts equal the corresponding `question_concat` strings. [CODI](https://github.com/zhenyi4/codi/blob/2c2314662c63e9f482ebc46614ffe9af17a241e5/test.py#L108-L121) concatenates train and test for SVAMP. Keep this comparison separate. MultiArith keeps both duplicate test rows. The two GSM-Hard sources match question and target strings in order. Their shared test questions with GSM8K and the conflicting labels are documented in the ledger. Sensitivity covers only the registered direct answer files, excluding intervention outputs. It keeps each file's grader fixed.

## Selection and source history

The December 3 Research email asks for validation-only checkpoint selection, a stricter fixed-compression comparison at c=4, and a mean-pooling control on Route B boundaries. The experiment plan gives an approximate progression target against c=5. The email says “about 8 points or more.” The exact 7.50 threshold was a local operational choice. No explicit instruction to lower it was established.

At development revision `74ae4d67fb30ab8af004f1c6f0c64a9ca4caf457`, `run_m3_12ep_gated.sbatch:76–104` reads test summaries. At that revision, `dlm/train/train_colar_codec_gen.py:394–408` and `dlm/train/train_phase2_colar.py:429–452` save final weights before evaluating test and writing those summaries. The same ordering appears in `train_phase2_token_mtp.py:398–402` and `train_llm_baseline.py:247–257`. The first four stopped launches and later passing slices are identified in the [record](../configs/offline_provenance.json). Example headers are `logs/m3_col7_c4_10ep_1_1099383.out:1–6` and `logs/m3_col7_10ep_4_1104718.out:1–6`.

The 42 chains support a fixed epoch endpoint. The final adapter paths, validation histories and single printed test summaries cannot exclude undocumented evaluations, prove the imported revision, or establish validation-only method selection. The CoLaR paper describes validation-based selection. Its [trainer](https://github.com/xiaomi-research/colar/blob/4d8aced1b0e17db0c52ea14dacf4f77c0543fdc4/src/configs/trainer/default.yaml#L21-L28) retains monitored checkpoints. Disclose the project's fixed-final policy separately from the plan's matched epoch budget. Future method choices should use a prespecified validation rule. A fresh evaluation on the same test split cannot restore independence.

## Scoring controls

- The GSM8K-Aug training split has 1,001,846 nonempty step strings. The arithmetic regex finds 1,001,839 matches, including 1,162 right sides that the numeric parser cannot read. Preserve the original step-count definition. The difference does not measure training loss or prove that rows were dropped.
- On test, 18 empty traces are outside the reconstruction subset. The detector flags no trailing junk on the remaining gold traces. Arithmetic validity accepts 4,281 of 4,282 steps. Row 319 is nonempty trace 313. The fraction rejection is reproducible in [step extraction](../dlm/eval/gsm8k_metrics.py#L134-L140) and [comparison](../dlm/eval/gsm8k_metrics.py#L269-L286). The offline check compares the gold token hash with the recorded singleton outputs. A corrected score requires the actual prediction and the specified protocol. Avoid applying a uniform offset to aggregates.
- The two logic test splits give 8,800 and 1,891 gold sentences respectively. All pass the current syntactic check. A reversed polarity can still parse. Repeated sentences can pass ValidStep while the separate [junk detector](../dlm/eval/colar_probe.py#L248-L259) flags repetition.
- At revision `417b9e07bac5a40eb40f2d680a182c578880ffb9`, `dlm/eval/gsm8k_metrics.py:228–244` used math labels on logic and `dlm/eval/colar_probe.py:248–252` checked math markers. The exclusion covers top-level test histograms for No-CoT, Token-MTP, both CoLaR variants and both codec generators across three seeds per logic task. Never infer trace failures from these answer-only summaries. Historical decoded trace categories and junk counts require saved generations or frozen reevaluation.

## Repeat the offline checks

Use the [probe replay instructions](codi_protocol.md#offline-probe-comparison) to generate the paired CPU files. Set `ARTIFACTS` to a checkout with the logic data and prediction files, `TRAINING` to the checkout with logs and epoch histories, `CACHE` to the datasets cache, and `GENERATED` to the temporary ProntoQA checkout above. Run from the development repository.

```bash
python -m scripts.check_provenance --root "$ARTIFACTS" --training "$TRAINING" \
    --cache "$CACHE" --upstream "$UPSTREAM" --generated "$GENERATED" \
    --trials "$TRIALS" --tokenizer "$WEIGHTS/colar/models/llms/Llama-3.2-1B-Instruct/tokenizer.json"
```

The upstream directory must contain the Coconut and ProntoQA repositories. Source-only verification checks the record and code hashes. Full artifact verification also rereads the selection history, disputed answer decisions and logic histograms. Repeating upstream generation and the CPU comparison requires the separate offline procedure.

## Score recovery

The [sensitivity calculation](../results_log.md#offline-scoring-sensitivity) isolates one failure in the CPU reconstruction check. It leaves production code and every historical observation unchanged. Repeat it with the paired files and pinned tokenizer from the CPU experiment.

```bash
python -m scripts.check_score_recovery --root "$ARTIFACTS" --trials "$TRIALS" \
    --tokenizer "$WEIGHTS/colar/models/llms/Llama-3.2-1B-Instruct/tokenizer.json"
```

The checker tokenizes the two strings observed in the earlier CPU replay and requires a unique match to each saved singleton hash. It checks the complete paired record digest, unchanged prefix across widths, and original and trimmed scores. It assigns the middle step credit only if its right side equals the rational number 3/4. The other two step values must already match. Each question has equal weight. Changing one of three steps on one of 1,301 traces adds 100/(3 × 1,301) percentage points. This says nothing about extra decoded text after the prefix. Keep the separate trailing-junk checks.

For the historical logic files the checker recovers incorrect-answer totals from full denominators and saved accuracy. It independently checks the five stored answer samples in each of the 30 non-adapter files against the corresponding split prefix. The six No-CoT files contribute aggregate counts only. The samples have no question IDs of their own. Their label order cannot establish example identity.

The separate Route B proof file contains questions and indices. The checker compares them to the first five test rows, rebuilds chunks from the pinned tokenizer and checks every saved separator event, answer token sequence and decoded trace. See [the producer](../scripts/run_residual_rescores.py#L783-L843) and `logs/rescore_p34_1156580.out`. The producer processes one proof at a time. Its general rescore banner lists batch 32. The checks cover recorded behavior only. The log cannot establish independent weight replay or scheduler success.

The source verifier checks code and record hashes. The full disk verifier rereads the logic summaries, sample proofs and producer logs. The separate command above also checks tokenizer identity and the paired CPU files.
