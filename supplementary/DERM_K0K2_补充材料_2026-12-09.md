# Supplementary Material

**Clinical context beats textbook dermoscopy rules for smartphone skin lesions with frozen vision–language models: a paired, placebo-controlled study**

Guoqi Li, Wenwei Zhu

---

## Contents

- Table S1 — AUROC by arm, experiment K0 (all six arms, three models)
- Table S2 — AUROC by arm, experiment K2 (all six arms, three models)
- Note on the replication and on cross-family comparability

---

**Table S1. AUROC by arm, experiment K0.** n = 200 paired images (200 patients; 104 malignant). Same images and scoring path in all arms. The Qwen columns are the original runs; the InternVL3.5-8B column was produced by the replication described in the main text (§2.2).

| Arm | InternVL3.5-8B | Qwen3-VL-8B | Qwen2.5-VL-3B |
|---|---|---|---|
| A_visual | 0.6288 | 0.7354 | 0.5968 |
| F_empty_ctx | 0.6085 | 0.7388 | 0.6532 |
| B_meta_raw | 0.8329 | 0.8509 | 0.6961 |
| C_meta_curated | 0.8081 | 0.8240 | 0.7457 |
| D_meta_shuf | 0.5666 | 0.5795 | 0.5420 |
| E_meta_only | 0.8299 | 0.8116 | 0.5926 |

Arm codes: A, image only; F, all curated field names with every value set to `not reported`; B, all permissible clinical fields in raw form; C, curated subset (age, region, diameter, itch, grew, bleed, changed, skin cancer history); D, metadata permuted across patients; E, metadata text with a blank image.

**Table S2. AUROC by arm, experiment K2.** Same 200 images and three models as Table S1.

| Arm | InternVL3.5-8B | Qwen3-VL-8B | Qwen2.5-VL-3B |
|---|---|---|---|
| A_visual | 0.6288 | 0.7354 | 0.5968 |
| G_book_abcd | 0.6066 | 0.6616 | 0.5893 |
| J_rules_inv | 0.6232 | 0.6278 | 0.5633 |
| H_book_7point | 0.5858 | 0.7066 | 0.6104 |
| I_meta_abcd | 0.7762 | 0.7836 | 0.6898 |
| C_meta_curated | 0.8081 | 0.8240 | 0.7457 |

Arm codes: A, image only (identical to K0 arm A); G, ABCD rule text; H, 7-point checklist text; J, the ABCD scaffolding with every cue reversed; I, curated clinical facts plus ABCD rule text; C, identical to K0 arm C.

---

## Note on the replication and on cross-family comparability

The InternVL3.5-8B column was collected after the two Qwen columns, using the same 200 test images, the same six arms, and the same prompt texts. Prompts were not adapted to the new tokenizer. Contrasts are therefore comparable *within* each model, which is what the cross-family check requires: each contrast is a paired difference computed on the same images within one model, and what is compared across families is the sign and significance of that difference.

Visual budgets are not equal across families. The Qwen models use 729 visual tokens (756×756 and 864×864 canvases respectively); InternVL3.5-8B uses 1024, because its native grid is four 448-pixel tiles of 256 tokens each and no sub-tile setting reproduces 729 without breaking that structure. Equal-budget comparison across architectures is a separate question and is not attempted here. Because a higher budget generally helps a model, the InternVL column should not be read as a like-for-like measure of model quality; it is a replication of the *direction* of each contrast in a third, independently trained model.

The answer anchors did not have to be reconciled. In all three checkpoints, `malignant` and `benign` each map to a single token, and to the same token id (93229 and 64209), so the constrained candidate set is literally identical across families. This is convenient but it also has an implication that should be stated: InternVL3.5-8B shares the tokenizer lineage of the Qwen models, so the two families are less independent than the labels suggest. They differ in architecture, pretraining data and training recipe, but not in the representation of the two answer words. A replication in a model with an unrelated tokenizer (for example an InternVL build with a different vocabulary, or a model whose answer words are multi-token) would test the finding more severely, and we have not run one.

Two contrasts did not behave identically across families and are discussed in the main text: D−F carries the same (negative) sign in all three models but reaches significance only in the Qwen pair, and G−J is positive only in Qwen3-VL-8B.
