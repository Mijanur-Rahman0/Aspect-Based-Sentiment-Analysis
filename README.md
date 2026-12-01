# Aspect-Level Sentiment Analysis on Code-Mixed Bangla E-Commerce Reviews

A leakage-controlled benchmark of aspect-level polarity classification on **EComReviews-BD**, comparing single encoders, class-reweighted training and dual-encoder fusion (including our AGCF-Hybrid) for Bengali, English and Banglish reviews.

## Problem card

| | |
|---|---|
| **Sample** | One *(product category, aspect, review)* pair from a Bangladeshi e-commerce review in which that aspect is mentioned, e.g. *(Earbuds, Battery, "sound valo kintu battery 2 ghontao jay na")*. |
| **Target** | Polarity of that aspect: **positive** or **negative** (25.8% negative). |
| **Decision** | Tell sellers and the platform which product features customers complain about, so that negative aspects (battery, durability, delivery, …) are flagged and grouped by product and category. |
| **Costly error** | Predicting **positive for a real complaint**. The complaint is then hidden from the seller. Negatives are the minority, so we report negative-class F1, recall, PR-AUC and MCC beside macro-F1. |

## Dataset

**EComReviews-BD**: 20,685 product reviews in 19 categories, with category-specific aspect labels (positive / negative / not mentioned).

- Paper: R. F. Haque *et al.*, "EComReviews-BD: A benchmark dataset for aspect-based sentiment analysis on multilingual Bangladeshi e-commerce reviews," *Data in Brief*, vol. 69, 113314, 2026. [doi:10.1016/j.dib.2026.113314](https://doi.org/10.1016/j.dib.2026.113314)
- Kaggle copy used here: `mijanurrahmanhridoy/ecomreviews-bd` (file `Product_Reviews_Main.xlsx`).
- After de-duplication (NFKC + punctuation-insensitive hashing; 231 copies merged, 1 conflicting group removed): **24,694 pairs, 13,395 unique reviews, 82 aspects**.

## How to run

1. Create a Kaggle notebook and import `EComReviews_BD_ABSA_v9_FINAL.ipynb`.
2. **Settings:** Accelerator **GPU T4 x2**; **Internet ON** (needs a phone-verified Kaggle account).
3. **Add Input:** the EComReviews-BD dataset. The notebook finds `Product_Reviews_Main.xlsx` anywhere under `/kaggle/input`.
4. **Save Version → Save & Run All (Commit).** A 2-minute smoke test runs first; the full study (90 fold runs on two GPUs) takes about 10.5 h.
5. Download `paper_assets.zip` from the output: tables (CSV + LaTeX), figures and `results_summary.md`.

If the time budget is reached, attach that run's output as Input and run again: finished folds are reused (`RESUME_FROM = "auto"`).

**Protocol:** 5-fold cross-validation grouped by review (no review in two folds), grouped dev split for early stopping, seed 42 plus two extra seeds for five models, review-level sign test and bootstrap CIs with Holm correction.

## Final results

Seed 42, mean over 5 folds (%). Full tables are in the paper and in `paper_assets/`.

| Model | Params (M) | Macro-F1 | F1-neg | MCC ×100 | Neg. PR-AUC |
|---|---:|---:|---:|---:|---:|
| TF-IDF + LR | – | 82.18 | 74.12 | 64.62 | 80.28 |
| XLM-R-base | 278 | 86.44 | 79.86 | 72.88 | 87.24 |
| BanglaBERT | 110 | 86.58 | 80.08 | 73.21 | 87.01 |
| BanglaBERT + focal loss | 110 | 86.49 | 80.21 | 73.18 | 87.24 |
| BanglishBERT | 110 | 86.62 | 80.01 | 73.32 | 87.00 |
| Late fusion (XLM-R + BanglishBERT) | 388 | 87.40 | 81.19 | 74.84 | 88.50 |
| AGCF-Hybrid + focal (ours) | 395 | 86.42 | 79.99 | 72.97 | 87.06 |
| **XLM-R-large** | 560 | **88.03** | **82.27** | **76.08** | **89.22** |

**Findings:**
- XLM-R-large is significantly better than every other model.
- No learned fusion beats a single base-size encoder, and the training-free late fusion beats every learned fusion.
- Class reweighting raises negative recall but leaves macro-F1 unchanged.
- Mixed-script reviews are 4.2–5.4 macro-F1 points harder for every model.
- Removing the 1.57% of test pairs that have a near-duplicate in training changes macro-F1 by at most 0.10 points.

## Paper we followed

We follow the dataset paper above (Haque *et al.*, 2026) for the data and the aspect schema. It reports aspect extraction and joint aspect–sentiment pairs on one random split. We study the polarity subtask with gold aspects and use grouped cross-validation, repeated seeds and significance tests. The model input follows the auxiliary-sentence formulation of Sun *et al.* (NAACL 2019, [doi:10.18653/v1/N19-1035](https://doi.org/10.18653/v1/N19-1035)).

Our paper: *Do Dual Encoders Help? A Leakage-Controlled Benchmark of Aspect-Level Sentiment Analysis on Code-Mixed Bangla E-Commerce Reviews* (under review).
