# The Geometry of Truth on LLaMA-2-13B, plus a polarity-erased mass-mean probe

CSC 592 final project.

## Summary

This project reproduces *The Geometry of Truth* (Marks & Tegmark, COLM 2024) on LLaMA-2-13B, using the authors' original code, and extends it with a **polarity-erased mass-mean probe (PE-MM)**. The paper shows that true and false statements are linearly separated in a model's activations and that probes along this "truth direction" generalize across datasets. Our reproduction confirms this, but also shows that probes trained only on affirmative statements fail on negated ones: a mass-mean (MM) probe trained on `cities` scores 77.5% on `neg_cities`, and probes trained on `sp_en_trans` or `larger_than` score 5–8% on their negations. PE-MM removes a polarity-sensitive truth direction from the activations before fitting the paper's mass-mean probe. Removing a topic's own polarity direction brings these probes to 97–100%, close to the paper's probe trained on the negated data, which shows the failure is essentially one-dimensional. Borrowing the polarity direction from a different topic helps only `cities` (76.1% to 88.5%), because polarity directions are only about 24% shared across topics. Steering experiments agree with this picture.

## Repository layout

```
README.md
polarity_erased_mass_mean/     PE-MM extension (our code)
  polarity_probe.py            PE-MM probe and the polarity-direction estimate
  exp1_alignment.py            Exp. 1: are polarity directions shared across topics? (layers 8-16)
  exp2_generalization.py       Exp. 2: generalization of PE-MM vs the paper's probes (5 seeds)
  exp3_steering.py             Exp. 3: causal steering on affirmative and negated statements
geometry-of-truth/             the original repository (saprmarks/geometry-of-truth, commit 5d1c630)
```

`geometry-of-truth/` is the [original repository](https://github.com/saprmarks/geometry-of-truth) with its git history removed. Its code, notebooks, datasets and plots are unchanged. The only edit is a `[llama-3.1-8b]` section added to `config.ini`, which none of the results below use. The four files in `experimental_outputs/` start empty (`[]`), as in the original; the scripts append results to them.

## Setup

Requirements: Linux, Python 3.11, an NVIDIA GPU with at least 32 GB of memory for LLaMA-2-13B in bf16 (we used 48–80 GB cards), and about 30 GB of disk for the model and 125 GB for the activations.

The original code uses two incompatible versions of the `nnsight` library, so two environments are needed. The versions are pinned on purpose: newer `transformers` releases change the decoder-layer output the code indexes, and `nnsight` 0.1 does not work with newer `torch`. Run the setup from the repository root:

```bash
# Environment 1: activations, notebooks, PE-MM experiments 1-2 (nnsight 0.2)
python3.11 -m venv venv && source venv/bin/activate
pip install torch==2.4.1 transformers==4.44.2 accelerate==0.34.2 nnsight==0.2.21 \
    sentencepiece protobuf pandas==2.2.3 "numpy<2" plotly==5.24.1 nbformat tqdm \
    matplotlib scikit-learn jupyterlab ipykernel kaleido==0.2.1
deactivate

# Environment 2: patching, interventions, few-shot, PE-MM experiment 3 (nnsight 0.1)
python3.11 -m venv venv-nnsight01 && source venv-nnsight01/bin/activate
pip install torch==2.1.2 torchvision==0.16.2 transformers==4.36.2 accelerate==0.25.0 \
    diffusers==0.25.1 nnsight==0.1.18 sentencepiece protobuf pandas==2.1.4 "numpy<2" \
    plotly==5.24.1 tqdm matplotlib huggingface_hub==0.20.3
deactivate
```

`kaleido` is not in the original requirements; the data-explorer notebook needs it to export images. `huggingface_hub==0.20.3` is needed because `diffusers` 0.25 uses a function removed in later releases.

### Model download

LLaMA-2 is gated: accept the license at <https://huggingface.co/meta-llama/Llama-2-13b-hf> first. Then, in environment 1:

```bash
export HF_TOKEN=<HF_TOKEN>             # your Hugging Face access token
export HF_HOME=$SCRATCH/hf-cache       # optional: where the ~26 GB of weights are stored
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('meta-llama/Llama-2-13b-hf', allow_patterns=['*.json', '*.safetensors', 'tokenizer.model'])"
```

Export the same `HF_HOME` in every new shell or batch job, so the scripts find the downloaded weights. Once the weights are downloaded, `export HF_HUB_OFFLINE=1` lets jobs run on compute nodes without internet access.

## Reproducing the paper (LLaMA-2-13B)

Run every step from inside `geometry-of-truth/`: the original scripts read `config.ini`, `datasets/` and `experimental_outputs/` relative to the current directory. The environments live one level up:

```bash
cd geometry-of-truth
source ../venv/bin/activate              # environment 1: steps 1 and 5
source ../venv-nnsight01/bin/activate    # environment 2: steps 2, 3 and 4 (run `deactivate` before switching)
```

On a cluster, wrap each step in a batch job that does the `cd`, the `source` and the `export HF_HOME=...`. The times are what we measured.

**1. Activations** (environment 1, about 1.5 h):

```bash
python generate_acts.py --model llama-2-13b --layers 8 9 10 11 12 13 14 15 16 --device cuda:0 \
    --datasets cities neg_cities larger_than smaller_than sp_en_trans neg_sp_en_trans \
               cities_cities_conj cities_cities_disj companies_true_false \
               common_claim_true_false counterfact_true_false likely
# extra layers for the data-explorer layer sweep
python generate_acts.py --model llama-2-13b --layers 6 36 --device cuda:0 \
    --datasets sp_en_trans larger_than cities_cities_conj
```

**2. Patching** (environment 2, about 4 min):

```bash
python patching.py --model llama-2-13b --device cuda:0
```

**3. Interventions** (environment 2, about 20 min for all 26 settings):

```bash
run() { python interventions.py --model llama-2-13b --device cuda:0 --val_dataset sp_en_trans "$@"; }
run --probe LRProbe --train_datasets cities --intervention none --subset true    # baselines
run --probe LRProbe --train_datasets cities --intervention none --subset false
for probe in LRProbe MMProbe; do
  for train in "cities" "cities neg_cities" "larger_than" "larger_than smaller_than" "likely"; do
    run --probe $probe --train_datasets $train --intervention add      --subset false
    run --probe $probe --train_datasets $train --intervention subtract --subset true
  done
done
for train in "cities neg_cities" "larger_than smaller_than"; do
  run --probe CCSProbe --train_datasets $train --intervention add      --subset false
  run --probe CCSProbe --train_datasets $train --intervention subtract --subset true
done
```

**4. Few-shot baseline** (environment 2, about 6 h in total):

```bash
python few_shot.py --model llama-2-13b --device cuda:0 --batch_size 1 \
    --datasets cities neg_cities larger_than smaller_than sp_en_trans neg_sp_en_trans \
               cities_cities_conj cities_cities_disj companies_true_false \
               common_claim_true_false counterfact_true_false
```

Two notes on this step:

- **`--batch_size 1` is required.** The script reuses a batch-1 prompt cache for every batch (the code that would expand it is commented out), so any larger batch size crashes.
- **Long runs slow down unless `gc.collect()` is disabled.** `nnsight` 0.1 calls `gc.collect()` after every forward pass, and each call gets slower as results accumulate; on `counterfact_true_false` (32k statements) the run went past 11 h with the GPU idle. We ran the unchanged script through a small launcher that turns `gc.collect()` into a no-op, which changes no computation (Python's automatic garbage collection still runs). With it, `counterfact_true_false` took 4 h 10 min. Save this as `geometry-of-truth/run_no_gc.py`:

  ```python
  # run_no_gc.py -- usage: python run_no_gc.py few_shot.py <few_shot.py arguments>
  import gc, os, runpy, sys
  gc.collect = lambda *args, **kwargs: 0
  script = os.path.abspath(sys.argv[1])
  sys.argv = sys.argv[1:]
  sys.path.insert(0, os.path.dirname(script))
  runpy.run_path(script, run_name="__main__")
  ```

  and run the same command through it:

  ```bash
  python run_no_gc.py few_shot.py --model llama-2-13b --device cuda:0 --batch_size 1 --datasets ...
  ```

  Few-shot picks its 5 example statements at random with no fixed seed, so repeated runs can differ by several points.

**5. Notebooks** (environment 1, a few minutes each). Start `jupyter lab` from `geometry-of-truth/` with environment 1 active, on a machine with a GPU (`dataexplorer` and `generalization` load activations onto `cuda:0`), and run one notebook at a time. `patching.ipynb` plots the results of step 2, and `generalization.ipynb` uses the few-shot results of step 4. The notebooks were written for LLaMA-2-70B, so two edits are needed for 13B:

- `dataexplorer.ipynb`: replace `llama-2-70b` with `llama-2-13b`, and `model_size='13B'` with `model=model`.
- `patching.ipynb`: replace `meta-llama/Llama-2-70b-hf` with `meta-llama/Llama-2-13b-hf`.

`generalization.ipynb` runs as is, except that cells 6–9 compare 7B, 13B and 70B and fail with only 13B results.

### Batching check

`generate_acts.py` reads each statement's activation at the last token position while processing statements in batches. We verified that padding never ends up in that position: `nnsight` pads on the left, and activations computed one statement at a time match the batched ones (cosine similarity ≥ 0.9996). The same holds for the batched intervention runs.

## Running the PE-MM extension

These scripts expect `geometry-of-truth/` next to `polarity_erased_mass_mean/` and the layer 8–16 activations from step 1, and they need a GPU. They find all paths themselves, so they can be run from anywhere; the commands below assume the repository root (`cd ..` if you are still in `geometry-of-truth/`). Results are written to `polarity_erased_mass_mean/results/`, which is created automatically.

```bash
source venv/bin/activate
python polarity_erased_mass_mean/exp1_alignment.py        # polarity alignment, layers 8-16 (minutes)
python polarity_erased_mass_mean/exp2_generalization.py   # PE-MM vs LR / MM / REF-MM, 5 seeds (minutes)
deactivate

source venv-nnsight01/bin/activate
python polarity_erased_mass_mean/exp3_steering.py         # steering, loads LLaMA-2-13B (a few minutes)
```

## Main results

LLaMA-2-13B, probes at layer 14, mean over 5 seeds. MM is the paper's mass-mean probe trained on affirmative statements only; REF-MM is the paper's recommended setup, MM trained on the topic plus its negation.

**Same-topic polarity.** The polarity direction is estimated from the training topic's own statement/negation pair (training splits only), and the probe is then fitted on affirmative statements. Accuracy on the held-out 20% of the negated dataset (%):

| Probe trained on → tested on | MM (paper) | PE-MM, own-topic polarity | REF-MM (paper, trained on negations) |
|---|---|---|---|
| `cities` → `neg_cities` | 77.5 | 99.7 | 99.9 |
| `sp_en_trans` → `neg_sp_en_trans` | 5.4 | 96.9 | 99.4 |
| `larger_than` → `smaller_than` | 7.5 | 97.7 | 99.8 |

Transfer: the cities probe with its own polarity removed also reaches 93.1% on `neg_sp_en_trans` (MM 17.0) and 77.7% on `smaller_than` (MM 54.3). Produced by `polarity_erased_mass_mean/exp2_generalization.py` (method PE-MM-own).

This version uses the same negated labels as REF-MM and scores slightly below it, so it is a diagnostic: it shows that one direction accounts for the failure on negations.

**Cross-topic polarity.** The polarity direction comes from a different topic's statement/negation pair, so no negated data from the training topic is used. Accuracy on the full negated dataset (%):

| Probe trained on → tested on | MM (paper) | PE-MM, polarity from another topic |
|---|---|---|
| `cities` → `neg_cities` | 76.1 | 88.5 (89.5 using both other pairs) |
| `sp_en_trans` → `neg_sp_en_trans` | 6.3 | 6.5–6.8 (no gain) |
| `larger_than` → `smaller_than` | 7.5 | 7.3–7.5 (no gain) |

For the `cities` probe, the average accuracy over all test datasets rises from 81.4% to 83.5%, matching REF-MM (83.2%) without any negated cities.

Other findings:

- **Polarity is mostly topic-specific (exp. 1).** The polarity directions of `cities` and `sp_en_trans` have a cosine similarity of only 0.24 at layer 14 (0.19–0.27 across layers 8–16), and the comparative reversal in `larger_than`/`smaller_than` is unrelated to both (≤ 0.08). This is why borrowing a polarity direction helps only `cities`.
- **Steering (exp. 3).** Directions with a borrowed polarity direction removed are almost identical to MM (cosine ≥ 0.98) and steer the model's TRUE/FALSE answers like it. The own-topic direction is close to REF-MM's (cosine 0.93, against 0.59 for MM) and steers almost as strongly as REF-MM, including on negated statements.

## Hardware

All runs used one NVIDIA GPU per job on a SLURM cluster: Quadro RTX 8000 48 GB for the activations; A100 80 GB for patching and few-shot; L40S 48 GB for interventions, part of the few-shot runs and the PE-MM experiments; and RTX 8000, M40 and V100 cards for the notebooks. The `nnsight` 0.1 environment needs an Ampere-or-newer GPU (A100, L40S, A40): its `torch` 2.1 has no bf16 attention kernel for older cards.

## Credits

- Samuel Marks and Max Tegmark, *The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets*, COLM 2024. The code, datasets and plots in `geometry-of-truth/` are theirs, from <https://github.com/saprmarks/geometry-of-truth> (commit `5d1c630`). That repository has no license, so its contents remain the authors'.
- Lennart Bürger, Fred A. Hamprecht and Boaz Nadler, *Truth is Universal: Robust Detection of Lies in LLMs*, NeurIPS 2024. PE-MM builds on their model of a general truth direction t_G and a polarity-sensitive direction t_P.

## Contact

Shirish Khanal  
shirish.khanal@uri.edu
