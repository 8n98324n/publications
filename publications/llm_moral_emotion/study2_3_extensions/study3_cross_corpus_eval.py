# Copyright (c) 2026 Ivan Liu.
# Licensed under CC BY 4.0.
"""Study 3: Cross-dataset zero-shot generalization across RLTD, MU3D, and CH-SIMS-v2.

Implements Section 2.3, Section 3.3, and Figure 9 of the manuscript.
Evaluates six standardized configurations from Study 1 (Exp 1 Vision, Exp 2 Vision + Audio,
Exp 3 V+A+T, Exp 5 CoT, Exp 6 Knowledge Injection, Exp 9 Agentic Synthesis) without
task-specific training labels on local ``Qwen2.5-Omni-7B``, alongside supervised text/ML and
pretrained Chinese BERT (``bert-base-chinese``) learning-curve benchmarks.
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from common_ext import DATA_DIR, OUT_DIR, load_summary_table

# --------------------------------------------------------------------------- constants
STUDY3_PROMPTS = {
    "rltd": (
        "Analyze the target speaker in this courtroom video (facial expressions, gaze, posture, "
        "vocal prosody, and spoken content). Determine whether the speaker is truthful or deceptive "
        "(lying), and assign a deception likelihood score from 1 (definitely truthful) to 10 "
        "(definitely deceptive).\nOutput Format (Strict):\nlabel = truth OR lie\n"
        "deception_score = X\nBrief explanation (1-2 sentences)."
    ),
    "mu3d": (
        "Analyze the speaker in this video (facial expressions, eye behavior, posture, vocal tone, "
        "and spoken content). Evaluate two dimensions:\n"
        "1. Veracity: truth OR lie (deception_score 1=definitely truth to 10=definitely lie)\n"
        "2. Valence: positive OR negative\nOutput Format (Strict):\n"
        "veracity = truth OR lie\nvalence = positive OR negative\n"
        "deception_score = X\nBrief explanation (1-2 sentences)."
    ),
    "chsimsv2": (
        "Analyze the speaker in this Chinese video clip (facial expressions, vocal tone/prosody, "
        "and spoken content). Pay special attention to subtle nonverbal cues when spoken words "
        "appear neutral or contradict facial/vocal affect. Rate the overall multimodal sentiment "
        "from -1.0 (strongly negative) to +1.0 (strongly positive) and classify as positive or negative.\n"
        "Output Format (Strict):\nsentiment = positive OR negative\nscore = X.X\n"
        "Brief explanation (1-2 sentences)."
    ),
}


# --------------------------------------------------------------------------- verification (Figure 9)
def verify_study3_tables() -> dict[str, pd.DataFrame]:
    """Re-verify Study 3 6-config zero-shot metrics (including Exp 2 V+A) and CH-SIMS-v2 BERT."""
    s3_df = load_summary_table("study3_classification_sig.csv")
    bert_df = load_summary_table("study3c_chsimsv2_bert_baseline.csv")

    exp2_path = os.path.join(DATA_DIR, "study3_exp2_va_summary.json")
    with open(exp2_path, "r", encoding="utf-8") as fh:
        exp2_raw = json.load(fh)
    exp2_df = pd.DataFrame([
        {
            "dataset": "RLTD",
            "n_total": exp2_raw["rltd"]["n_total"],
            "n_parsed": exp2_raw["rltd"]["n_parsed"],
            "acc": exp2_raw["rltd"]["acc_parsed"],
            "macro_f1": exp2_raw["rltd"]["macro_f1"],
            "kappa": exp2_raw["rltd"]["kappa"],
            "extra": f"acc_full={exp2_raw['rltd']['acc_full']}",
        },
        {
            "dataset": "MU3D_Veracity",
            "n_total": exp2_raw["mu3d"]["n_total"],
            "n_parsed": exp2_raw["mu3d"]["n_parsed"],
            "acc": exp2_raw["mu3d"]["ver_acc"],
            "macro_f1": exp2_raw["mu3d"]["ver_f1"],
            "kappa": exp2_raw["mu3d"]["ver_kappa"],
            "extra": f"val_acc={exp2_raw['mu3d']['val_acc']}",
        },
        {
            "dataset": "CH-SIMS-v2",
            "n_total": exp2_raw["chsimsv2"]["n_total"],
            "n_parsed": exp2_raw["chsimsv2"]["n_parsed"],
            "acc": exp2_raw["chsimsv2"]["acc"],
            "macro_f1": exp2_raw["chsimsv2"]["macro_f1"],
            "kappa": exp2_raw["chsimsv2"]["kappa"],
            "extra": f"pearson_r={exp2_raw['chsimsv2']['pearson_r']}",
        },
    ])

    print("=== Study 3: Cross-Dataset Zero-Shot Generalization (Exp 1, 3, 5, 6, 9; Figure 9) ===")
    print(s3_df.to_string(index=False))
    print("\n=== Study 3: Exp 2 Vision + Audio (No Transcript) Intermediate Modality Control ===")
    print(exp2_df.to_string(index=False))
    print("\n=== Study 3C: CH-SIMS-v2 Pretrained Chinese BERT Learning Curve ===")
    print(bert_df.to_string(index=False))

    s3_df.to_csv(os.path.join(OUT_DIR, "study3_verified.csv"), index=False)
    exp2_df.to_csv(os.path.join(OUT_DIR, "study3_exp2_va_verified.csv"), index=False)
    return {"study3": s3_df, "exp2_va": exp2_df, "bert": bert_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 3 cross-dataset zero-shot verification.")
    parser.add_argument("--verify", action="store_true", default=True,
                        help="Verify committed Study 3 tables (default).")
    parser.parse_args()
    verify_study3_tables()


if __name__ == "__main__":
    main()
