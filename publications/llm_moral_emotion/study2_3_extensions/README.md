# study2_3_extensions — reproduction modules for Study 2, Study 3, and Supplementary Section S3

This folder extends the original Study 1 codebase (which remains untouched in `../statistical_analysis/`, `../final/`, and `../utilities/`) with the open-weight replication, dual five-fold fine-tuning (`Exp 8a: SFT` and `Exp 8b: Head-FT`), six-configuration cross-dataset zero-shot benchmarks, and supplementary cross-corpus frozen-representation calibration reported in Sections 2.2–2.3, 3.2–3.3, Figures 5–6 and 8–9, and Supplementary Section S3 (Tables S1–S3, Figure S1) of our *Expert Systems with Applications* manuscript.

| Module | Manuscript sections | Items reproduced |
|---|---|---|
| `common_ext.py` | Sections 2.2–2.3; Supp. S3 | Shared paths, deterministic `SEED = 42`, `NB = 10_000` paired cluster bootstrap (Phipson–Smyth exact two-sided *p*), canonical 80-speaker MU3D ID normalizer (`WM13→WM013`, `WM19→WM019`), 10-bin ECE, exact McNemar, and OpenCV/ffmpeg media helpers |
| `study2_qwen25_replication.py` | Sections 2.2, 3.2; Figures 5–6, 8; Table S1 | Local open-weight `Qwen2.5-Omni-7B` replication on the Study 1 moral-emotion dataset (`N = 100`): zero-shot progression (`Exp 1–7, 9`), Holm-adjusted contrasts, dual five-fold fine-tuning (`Exp 8a: LoRA SFT` `.780` vs. `Exp 8b: Head-FT` `.750` `H_eos` / `.800` `H_mean`), and keyword-redacted silent-video controls (`N = 102`) |
| `study3_cross_corpus_eval.py` | Sections 2.3, 3.3; Figure 9 | Standardized 6-configuration zero-shot evaluation (`Exp 1, 2, 3, 5, 6, 9`, including intermediate `Exp 2: V+A` without transcript) of local `Qwen2.5-Omni-7B` across RLTD (`N = 108`, 44 trials), MU3D (`N = 320`, 80 canonical speakers), and CH-SIMS-v2 (`N = 228` / matched non-neutral `N = 208` vs. pretrained `bert-base-chinese`) |
| `exp8b_head_readout.py` | Section 2.2/3.2 (`Exp 8b`); Supp. S3 (Tables S2–S3, Figure S1) | Frozen-representation head-only L2 linear classification & strictly nested `GroupKFold` Ridge regression on `H_eos` vs. `H_mean` (`model.model.norm`, `d = 3,584`), 10,000-resample paired cluster bootstrap for accuracy, ROC-AUC, Brier score, 10-bin ECE, MAE, RMSE, and calibration slope |

## How to run

```bash
cd publications/llm_moral_emotion/study2_3_extensions
python study2_qwen25_replication.py --verify
python study3_cross_corpus_eval.py --verify
python exp8b_head_readout.py --verify
```

All verification commands run deterministically from the sanitized summary tables in `data/` without requiring raw participant videos or GPU weights, and write verified tables into `outputs/`.
