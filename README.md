# Clinical facts help but textbook rules do not: prompt-level context in frozen vision–language models for smartphone skin lesions

Data, code, and results for the paired, placebo-controlled study of prompt-level clinical-fact injection into frozen vision–language models (VLMs) for smartphone skin-lesion triage.

This repository is the reproducibility package accompanying the manuscript submitted to *Computer Methods and Programs in Biomedicine*.

## What the study asks

Two questions, both with the model and the scoring path held frozen:

1. **K0** — Can structured clinical facts, supplied as text alongside the photograph, improve malignant-versus-benign discrimination, and is the gain attributable to content rather than to the mere presence of text?
2. **K2** — Do established dermoscopy rules (ABCD, 7-point checklist) transfer to smartphone photographs, or do they fail because they encode cues the imaging modality does not expose?

## Headline results

| | InternVL3.5-8B | Qwen3-VL-8B | Qwen2.5-VL-3B |
|---|---|---|---|
| Image only | 0.6288 | 0.7354 | 0.5968 |
| Curated clinical facts | 0.8081 | 0.8240 | **0.7457** |
| Raw clinical facts | **0.8329** | **0.8509** | 0.6961 |
| Textbook ABCD | 0.6066 | 0.6616 | 0.5893 |
| Curated facts + ABCD | 0.7762 | 0.7836 | 0.6898 |

All values are AUROC on the same 200 images (200 patients, 104 malignant). Bold marks the highest clinical-text arm in each column: raw facts in both 8B models, curated facts in the 3B model. The models disagree on which field set is better; the manuscript reports that disagreement rather than smoothing it. Textbook rules did not improve discrimination over image-only in any model, and appending them to clinical facts reduced AUROC in all three.

## Repository layout

```
code/
  derm_common.py        shared helpers (image loading, AUC, path resolution)
  make_splits.py        patient-level dev/test split construction
  derm_k0_score.py      K0 scoring: six arms x two models
  derm_k0_stats.py      K0 paired bootstrap contrasts and Holm correction
  derm_k2_score.py      K2 scoring: six arms x two models
  derm_k2_stats.py      K2 paired bootstrap contrasts and Holm correction
results/
  K0/, K2/              Qwen per-case scores, statistics JSON, run metadata
  K0_int/, K2_int/      InternVL3.5-8B replication, same layout
  cross_family_stats.json   AUROC and all contrasts, per model, with Holm p
  fig2_forest_3models.csv   figure data for the three-model forest plot
  K0_smol/, K2_smol/    SmolVLM2-2.2B attempt: a third tokenizer family (49,152
                        vocab) that failed to support the effect, kept because
                        the failure is informative and is reported in §4.4
supplementary/
  supplementary_material.md   arm-level AUROC tables (S1, S2) and the
                                     cross-family comparability note
splits/
  dev.csv, test.csv     patient-level split (test.csv is the FULL 1,627-row
                        test split, not the 200-image subset used in the
                        manuscript; the 200 are drawn deterministically from it
                        by derm_common.read_split(seed=42, n=200, balanced=True),
                        so the subset is reproduced from the seed alone)
figures/
  fig1_design.pdf       study design (vector)
  fig2_forest.pdf       paired AUROC contrasts (vector)
(prompt text is not stored as separate files; it is recorded verbatim in each
 run_meta_*.json)
```

Each `run_meta_*.json` records the exact prompt head, tail, arm-specific texts, field lists, token caps, seed, canvas size, and prompt version. Between them the two `run_meta` files and the two `*_stats` files contain everything needed to reconstruct any reported number.

## Getting the package

```bash
git clone https://github.com/liguoqi-buaa/derm-prompt-context-repro.git
cd derm-prompt-context-repro
```

The archive accompanying the submitted manuscript corresponds to tag `v1.0.0`.

## Data

The study uses **PAD-UFES-20**, a public dataset of smartphone skin-lesion photographs released with clinical metadata.

- Paper: Pacheco AGC et al., *Data in Brief* 2020;32:106221. doi:10.1016/j.dib.2020.106221
- Dataset: doi:10.17632/zr7vgbcyr2.1

The dataset is not redistributed here, in line with its release terms. Download it and arrange it as:

```
<PAD_UFES_ROOT>/
  raw/PAD-UFES-20/
    metadata.csv
    all_images/
      imgs_part_1/
      imgs_part_2/
      imgs_part_3/
```

Then point the code at it:

```bash
export PAD_UFES_ROOT=/path/to/pad-ufes-data
export PAD_UFES_SPLIT=$PWD/splits/test.csv   # or splits/dev.csv
export DERM_OUT=$PWD/outputs
```

## Environment

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

Model inference additionally requires a GPU with enough memory for the 3B and 8B checkpoints. The reported runs used a single RTX 4090. Scoring is deterministic given the seed and the input image hashes recorded in each results CSV.

## Independent reproduction

On 2026-12-10 the full pipeline was re-run on a second machine from this package
alone. All 7200 case-level probabilities matched the archived values within 1e-6
and all 36 arm-level AUROC values were identical to four decimals, including the
shuffled-context arm. Raw log and report: `reproduction/`.

## Reproduction time

A full rerun of both experiments for all three models (7,200 forward passes on
200 images x 6 arms x 6 runs) took **1,410 s (23.5 min)** on a single RTX 4090 D
with the versions listed above, including six model loads. Per-run times were
210-254 s. GPU utilisation fluctuated between 4% and 100% during a run, and the
8B models were only 19% slower than the 3B model, so the pipeline is limited by
image decoding and canvas construction rather than by matrix throughput; a
larger GPU should be expected to give 10-25%, not a multiple. See
`reproduction/reproduction_report_zh.md` for the full timing table.

## Reproducing the reported numbers

From the per-case scores, statistics can be recomputed without re-running inference:

```bash
python code/derm_k0_stats.py --csv results/K0/results_qwen2_5_vl_3b_20261126_150136.csv
python code/derm_k0_stats.py --csv results/K0/results_qwen3_vl_8b_20261126_150548.csv
python code/derm_k2_stats.py --csv results/K2/results_qwen2_5_vl_3b_20261126_155003.csv
python code/derm_k2_stats.py --csv results/K2/results_qwen3_vl_8b_20261126_155334.csv
```

Re-running inference from scratch (requires the dataset and model weights).
Set the paths first, then run each experiment:

```bash
export PAD_UFES_ROOT=/path/to/pad-ufes-data      # holds raw/PAD-UFES-20/
export PAD_UFES_SPLIT=$PWD/splits/test.csv
export DERM_OUT=$PWD/outputs
export DERM_MODELS=/path/to/local/model/dir      # or leave unset to use the HF cache

python code/derm_k0_score.py --model qwen2_5_vl_3b
python code/derm_k0_score.py --model qwen3_vl_8b
python code/derm_k2_score.py --model qwen2_5_vl_3b
python code/derm_k2_score.py --model qwen3_vl_8b
python code/derm_k0_score.py --model internvl3_5_8b
python code/derm_k2_score.py --model internvl3_5_8b
```

Cross-family consistency check over the archived scores (no GPU needed):

```bash
python code/cross_family_check.py results
```

## Statistical design

- Unit of analysis: the patient (n = 200).
- All arms score the same images, so every contrast is paired.
- Confidence intervals and p-values: patient-level bootstrap, 2,000 resamples, seed 42.
- Multiplicity: Holm step-down within each declared contrast family, applied separately to the three pre-registered K0 contrasts and the three pre-registered K2 contrasts. Diagnostic contrasts are reported with raw bootstrap p and labelled as such.
- Reporting follows the STARD-AI guideline (Sounderajah V et al., *Nat Med* 2025;31:3283-3289).

## Known limitations

- One public dataset and 200 test images, with three checkpoints that span two families but also share a
  tokenizer lineage: `malignant` and `benign` are the same single token ids in all three, so this is a
  replication across architectures and training recipes rather than across answer representations.
- Visual budgets are not equal: 729 tokens for the Qwen pair, 1024 for InternVL3.5-8B, 1377 for SmolVLM2.
- A fourth checkpoint from an unrelated tokenizer family (SmolVLM2-2.2B) was attempted and is archived here
  but excluded from the main analysis: every arm carrying clinical values fell below image-only
  (0.7205 to 0.4901-0.5802), and curated facts lowered AUROC by -0.2228. See §4.4.
- Arms C and D are not token-matched: shuffling values changes the injected token count in 150 of 200 cases. Length and content are therefore not fully separable by design; the residual length effect is bounded by the empty-scaffolding arm F rather than by C against D.
- Rule text was written by the study team from published descriptions and was not checked line by line against the original dermoscopy instruments.
- Constrained logit scoring yields no explanations.
- In the 8B model, the metadata-only arm (blank image, clinical text only) reached AUROC 0.8116, within 0.0124 of the best image-plus-facts arm. Much of the discriminative signal in this dataset resides in the clinical variables; the reported gains should not be read as gains in image understanding.

## Licence

Code is released under the MIT Licence (see `LICENSE`). Use of the derived numerical results is unrestricted; please cite the manuscript.

The MIT Licence covers the code in this repository. The two files under `splits/` are derived from PAD-UFES-20 and carry the same terms as the source dataset (CC BY 4.0, doi:10.17632/zr7vgbcyr2.1); they are included so that the reported numbers can be reproduced without redistributing any images.

## Citation

See `CITATION.cff`.
