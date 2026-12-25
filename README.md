# Does Synthetic Data Improve Low-Resource African Language Classification?

Can LLM-generated training data improve text classifiers for low-resource African languages?
This repository tests that question on sentiment classification for **Nigerian Pidgin (`pcm`)** and
**Yoruba (`yor`)** using the [NaijaSenti](https://github.com/hausanlp/NaijaSenti) corpus, with a
**native-speaker feasibility gate** that decides, before any model is trained, whether a language's
synthetic data is good enough to use.

> **Status:** Stage 1 (generation + human review) is complete. Nigerian Pidgin passed the gate and
> Yoruba did not. Stage 2 experiments are set up for Pidgin only; see [Results](#results).

---

## Contents

- [Overview](#overview)
- [Key findings so far](#key-findings-so-far)
- [Repository structure](#repository-structure)
- [Data](#data)
- [Method](#method)
- [Results](#results)
- [Reproducing the work](#reproducing-the-work)
- [Outputs](#outputs)
- [Limitations and notes](#limitations-and-notes)
- [Citation, license and acknowledgements](#citation-license-and-acknowledgements)

---

## Overview

The work is split into two Colab notebooks that must be run in order.

| Stage | Notebook | Purpose |
|-------|----------|---------|
| 1 | `NaijaSenti_Stage1_Feasibility_Review.ipynb` | Generate a small synthetic sample per language and export a review sheet for two independent native-speaker raters. |
| 2 | `NaijaSenti_Stage2_Pidgin_Yoruba_Experiments.ipynb` | Validate the completed ratings, apply the pre-registered gate, generate full synthetic training sets for languages that pass, train classifiers and run paired statistical comparisons. |

```
NaijaSenti train split
        |
        v
 [Stage 1] LLM generates ~30% of a 10% real subset -> quality filter
        |
        v
 56 items x 2 raters  ->  human ratings (fluency, naturalness, authenticity, label correctness)
        |
        v
 [Stage 2] Feasibility gate (pre-registered thresholds)
        |
        +-- language fails  -> excluded from augmentation, result documented
        |
        +-- language passes -> generate synthetic data (3 strategies x 2 fractions x 10 seeds)
                                  -> train (TF-IDF LR, AfroXLM-R) on conditions A/B/C/D
                                  -> paired bootstrap CIs, Wilcoxon tests, Holm correction
```

## Key findings so far

- **Nigerian Pidgin passed the feasibility gate.** Both raters scored the generated text well above the
  3.5 threshold on all three quality scales (about 4.25), and every sampled item had a correct sentiment label.
- **Yoruba failed the gate.** Mean fluency, naturalness and authenticity were all below 3.5 (about 2.3 to 2.5),
  so Yoruba is excluded from synthetic augmentation. Label correctness alone was high (96.7%), which suggests the
  generated Yoruba carries the right sentiment but does not read as natural Yoruba.
- **Inter-rater agreement differs sharply by language.** Agreement on the quality scales was only fair for
  Pidgin (kappa about 0.23 to 0.25) and substantial for Yoruba (about 0.66 to 0.72). See
  [Limitations](#limitations-and-notes) for how to read this.

## Repository structure

Suggested layout for this repository:

```
.
├── README.md
├── notebooks/
│   ├── NaijaSenti_Stage1_Feasibility_Review.ipynb
│   └── NaijaSenti_Stage2_Pidgin_Yoruba_Experiments.ipynb
└── data/
    └── feasibility_review/
        ├── feasibility_human_review_rater1_filled.csv   # rater 1's completed sheet
        ├── feasibility_human_review_rater2_filled.csv   # rater 2's completed sheet
        └── feasibility_human_review_filled.csv          # merged sheet (the file Stage 2 expects)
```

Each notebook writes its Python modules (`common.py`, `quality.py`, `generate.py`, and in Stage 2
also `train_eval.py` and `stats.py`) to the working directory with `%%writefile`. The shared modules
are identical across stages.

## Data

### Source corpus

[NaijaSenti](https://github.com/hausanlp/NaijaSenti) (`data/annotated_tweets`). The official train/dev/test
splits are used as-is. Labels are `negative`, `neutral` and `positive`. The notebooks clone the repository
automatically.

| Language | Split | Examples | Negative | Neutral | Positive |
|----------|-------|---------:|---------:|--------:|---------:|
| Nigerian Pidgin | train | 5,121 | 3,241 | 72 | 1,808 |
| Nigerian Pidgin | dev | 1,281 | 813 | 21 | 447 |
| Nigerian Pidgin | test | 4,154 | 2,326 | 431 | 1,397 |
| Yoruba | train | 8,522 | 1,872 | 3,108 | 3,542 |
| Yoruba | dev | 2,090 | 443 | 763 | 884 |
| Yoruba | test | 4,515 | 981 | 1,616 | 1,918 |

Pidgin is heavily imbalanced: only 72 neutral training examples, and the neutral share of the test set
(about 10%) is much larger than in training (about 1.4%).

### Human review data

`feasibility_human_review_*.csv` contains LLM-generated text and native-speaker ratings. Columns:

| Column | Description |
|--------|-------------|
| `language` | `pcm` or `yor` |
| `item_id` | e.g. `pcm_0001` |
| `generated_text` | The synthetic tweet being rated |
| `sentiment_label` | The label the generator was asked to express |
| `rater_id` | `rater_1` or `rater_2` |
| `fluency_1to5`, `naturalness_1to5`, `language_authenticity_1to5` | 1 to 5 ratings |
| `label_correct_yn` | Does the text actually express `sentiment_label`? (`yes`/`no`) |
| `notes` | Free-text rater comments |

The sheet holds 56 unique items (26 Pidgin, 30 Yoruba), each rated by both raters, for 112 rows. Pidgin has 26
rather than 30 items because only 6 neutral examples were generated at the feasibility sample size.

## Method

### 1. Synthetic data generation

- **Generator:** `gpt-4o-mini` (temperature 1.0), batches of 10 tweets per call. The Anthropic backend is also supported.
- **Prompt pool:** the generator only sees the exact real training subset that the classifier trains on, drawn with
  the same function and seed. This prevents leakage across seed subsets.
- **Real subsets:** stratified at 10% and 25% of the training split, with a floor of 20 examples per class
  (needed because Pidgin neutral has only 72 training examples).
- **Strategies:**
  - `example`: few-shot prompt with 8 real examples of the target label.
  - `class`: class-conditioned prompt with no real examples.
  - `diverse`: 5 real examples plus a random topic and style mix to push variety.
- **Volume:** Stage 1 uses a 0.30 generation ratio to limit API cost. Stage 2 uses 1.0 (as many synthetic
  examples as real ones, per class).

### 2. Automatic quality filtering

For every generated set, `quality.py`:

1. Drops empty rows and invalid labels, and removes exact duplicates (after lowercasing and whitespace normalisation).
2. Removes near-copies of the real training subset (character n-gram TF-IDF cosine similarity of 0.9 or higher).
3. Reports similarity to the **test set as a diagnostic only**. It is never used to filter.
4. Reports distinct-1 and distinct-2, mean length, and label agreement with a logistic regression trained on the real subset.

Stage 1 diagnostics for the feasibility samples:

| Language | Clean examples | Distinct-1 | Distinct-2 | Mean words | Label agreement with real-data classifier | Near-duplicates of test |
|----------|---------------:|-----------:|-----------:|-----------:|------------------------------------------:|------------------------:|
| Pidgin | 157 | 0.282 | 0.711 | 20.0 | 0.758 | 0.0 |
| Yoruba | 255 | 0.350 | 0.820 | 15.9 | 0.561 | 0.0 |

### 3. Native-speaker feasibility gate

Two independent native speakers rate up to 10 examples per sentiment class per language. A language proceeds to
Stage 2 only if **all** of these hold:

| Criterion | Threshold |
|-----------|-----------|
| Mean fluency | 3.5 or higher |
| Mean naturalness | 3.5 or higher |
| Mean language authenticity | 3.5 or higher |
| Label correctness | 80% or higher |
| Raters per item | 2 or more distinct raters |

Cohen's kappa is also reported per language (quadratic-weighted for the 1 to 5 scales).

### 4. Experimental conditions

| Config | Training data |
|--------|---------------|
| **A** | Real subset only (baseline) |
| **B** | Synthetic only (10% fraction only) |
| **C** | Real + synthetic |
| **D** | Real + size-matched random oversampling of real data (control) |

Condition **D** separates the effect of synthetic *content* from the effect of simply having a larger training set.

### 5. Models

- **Primary: TF-IDF + Logistic Regression.** Word 1 to 2 grams plus character 2 to 5 grams (`char_wb`),
  class-balanced, 10 paired seeds (0 to 9), real fractions 0.1 and 0.25.
- **Secondary (exploratory): [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base).** 3 epochs, learning rate 2e-5,
  batch size 32, max length 96, best checkpoint selected on dev macro-F1, 3 seeds, 10% fraction, one strategy per language.

### 6. Statistics

All comparisons are paired by seed, on macro-F1, scored on the official test set:

| Comparison | Question |
|------------|----------|
| **C − A** | Does synthetic augmentation beat real-only? |
| **C − D** | Does synthetic content beat simply adding more real examples? (key control) |
| **D − A** | What is the effect of training-set size alone? |

Paired bootstrap 95% CIs (10,000 resamples), Wilcoxon signed-rank tests (run only with 6 or more paired seeds),
Holm correction across all valid tests, and paired Cohen's d. Per-class precision/recall/F1 and confusion matrices
are saved for every run. The official test sets are used for final scoring only; thresholds and model choices are
not tuned on test performance.

## Results

### Feasibility review (completed)

| Language | Items | Fluency | Naturalness | Authenticity | Label correct | Two raters/item | Gate |
|----------|------:|--------:|------------:|-------------:|--------------:|:---------------:|:----:|
| Nigerian Pidgin | 26 | 4.250 | 4.250 | 4.269 | 100.0% | Yes | **Pass** |
| Yoruba | 30 | 2.467 | 2.283 | 2.467 | 96.7% | Yes | **Fail** |

Inter-rater agreement (Cohen's kappa):

| Language | Fluency | Naturalness | Authenticity | Label correctness |
|----------|--------:|------------:|-------------:|------------------:|
| Nigerian Pidgin | 0.249 | 0.249 | 0.229 | undefined (all items marked correct) |
| Yoruba | 0.663 | 0.715 | 0.663 | 0.000 |

### Augmentation experiments (Pidgin only)

*Not yet reported.* The saved Stage 2 notebook shows the Pidgin generation jobs, but training and statistics outputs
were not saved. Add the tables from `paired_comparisons.csv` and `macro_f1_summary.csv` here once the run completes:

| Fraction | Strategy | A (real only) | C (real + synthetic) | D (real + oversampled) | C − A [95% CI] | C − D [95% CI] |
|---------:|----------|--------------:|---------------------:|-----------------------:|---------------:|---------------:|
| 0.10 | example | | | | | |
| 0.10 | class | | | | | |
| 0.10 | diverse | | | | | |
| 0.25 | example | | | | | |
| 0.25 | class | | | | | |
| 0.25 | diverse | | | | | |

## Reproducing the work

### Requirements

- Google Colab (the notebooks use `google.colab` for secrets and file transfer), or adapt those cells for a local environment.
- An LLM API key: `OPENAI_API_KEY` (default backend) or `ANTHROPIC_API_KEY`. Store it as a **Colab Secret**; never commit keys.
- A GPU runtime for the AfroXLM-R experiments. The TF-IDF experiments run on CPU.
- Python packages are installed by the notebooks: `pandas`, `numpy`, `scikit-learn`, `scipy`, `matplotlib`, `openai`, `anthropic`, `transformers>=4.41`, `accelerate`, `sentencepiece`.

### Steps

1. **Stage 1.** Open `NaijaSenti_Stage1_Feasibility_Review.ipynb`, set `BACKEND` and `LLM_MODEL`, and run all cells.
   It writes `outputs_feasibility/feasibility_human_review_filled.csv`.
2. **Human review.** Give the sheet to two native speakers per language to complete **independently**.
   Raters fill in the three 1 to 5 scores, `label_correct_yn` and optional `notes` on their own rows.
3. **Merge.** If each rater returns a separate copy, combine them so there is one file with both raters' completed rows
   (this repository's `feasibility_human_review_filled.csv` was produced that way).
4. **Stage 2.** Open `NaijaSenti_Stage2_Pidgin_Yoruba_Experiments.ipynb` and upload the merged file when prompted.
   The notebook requires the filename to be exactly `feasibility_human_review_filled.csv`; it will copy a differently named
   upload to that name. Run all cells.

### Cost and runtime

The full Stage 2 grid is up to 60 generation jobs per language (2 fractions × 10 seeds × 3 strategies), which incurs
API costs. Generation is resumable: cleaned outputs that already exist are skipped. Training is also resumable via
`results.csv`.

## Outputs

Stage 2 writes to `outputs_publication_two_languages/` and bundles everything into
`naijasenti_pidgin_yoruba_publication_results.zip`:

| File | Contents |
|------|----------|
| `feasibility_review_summary.csv` | Gate metrics and kappas per language |
| `synthetic/*.csv`, `*.quality.json` | Generated data and per-run quality reports |
| `synthetic_quality_summary.csv` | Quality diagnostics aggregated by language, fraction and strategy |
| `results.csv` | Run-level metrics for every configuration |
| `confusion_matrices.csv` | Long-form confusion counts per run |
| `metric_summary.csv`, `macro_f1_summary.csv` | Aggregated metrics across seeds |
| `paired_comparisons.csv` | Mean differences, bootstrap CIs, Wilcoxon p-values, Holm-adjusted p-values, effect sizes |
| `plot_*.png` | Macro-F1 versus real-data fraction, per language and model |

## Limitations and notes

- **Small review sample.** The feasibility gate rests on 26 Pidgin and 30 Yoruba items, two raters each. The thresholds
  are a screening step, not proof of overall synthetic data quality.
- **Low Pidgin rater agreement.** Pidgin kappa is only fair (about 0.25) even though mean scores are high and similar across raters.
  This is typical when ratings cluster near the top of the scale (little variance), but it means the Pidgin quality
  scores should be interpreted with care. Label-correctness kappa is undefined for Pidgin because every item was marked correct.
- **Yoruba is excluded, not failed on labels.** Yoruba's label correctness was high; the failure is on fluency,
  naturalness and authenticity. Observed Yoruba synthetic-to-real label agreement from the automatic check was also lowest (0.561).
- **Neutral class in Pidgin.** With 72 real neutral training examples, the 20-per-class floor means neutral is
  over-represented at 10% relative to the true class ratio, and neutral synthetic data is limited to about 20 examples per run.
- **Single generator.** All synthetic data comes from one model (`gpt-4o-mini`) at one temperature.
- **Transformer strategy is fixed.** The Stage 2 text describes choosing one strategy per language from dev-set evidence, but the
  code currently hard-codes `diverse`. Either select it from dev results before the final run or describe it as a fixed choice.
- **Model naming.** The command-line default in `generate.py` is an Anthropic model, whereas the notebooks set the OpenAI
  backend with `gpt-4o-mini`. Check `BACKEND` and `LLM_MODEL` in the setup cell before running.
- **Secondary analysis is exploratory.** Three AfroXLM-R seeds are too few for confirmatory inference.

## Citation, license and acknowledgements

- **Dataset:** NaijaSenti. Please cite the original dataset paper (see the [NaijaSenti repository](https://github.com/hausanlp/NaijaSenti) for the reference) and respect its license.
- **Model:** [`Davlan/afro-xlmr-base`](https://huggingface.co/Davlan/afro-xlmr-base).
- **Native-speaker raters:** *add acknowledgement and consent/compensation details here.*
- **License:** *add a license for this repository's code and for the human-review data.*
- **Citation:** *add your name, affiliation and paper or preprint reference here.*
