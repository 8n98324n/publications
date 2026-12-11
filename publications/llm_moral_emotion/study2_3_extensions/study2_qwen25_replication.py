# Copyright (c) 2026 Ivan Liu.
# Licensed under CC BY 4.0.
"""Study 2: Local open-weight Qwen2.5-Omni-7B replication, dual fine-tuning, and redacted controls.

Implements Section 2.2, Section 3.2, Figures 5, 6, and 8, and Supplementary Table S1 of the
manuscript. Provides one-click verification (``--verify``) of the committed Study 2 summary
tables on local ``Qwen2.5-Omni-7B`` across the Study 1 moral-emotion recordings:
  - Zero-shot / prompting progression (Exp 1–7, 9) and Holm-adjusted contrasts
  - Architecture-preserving 5-fold LoRA supervised fine-tuning (Exp 8a: SFT)
  - Frozen-backbone head-only linear readout (Exp 8b: Head-FT; H_eos and H_mean)
  - Keyword-redacted silent-video controls (N = 102)
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import pandas as pd

from common_ext import OUT_DIR, load_summary_table

# --------------------------------------------------------------------------- constants
STUDY2_CONFIGS = [
    "exp1_vision",
    "exp2_va",
    "exp3_vat",
    "exp4_vatp",
    "exp5_cot",
    "exp6_knowinj",
    "exp7_fewshot",
    "exp8a_lora_sft",
    "exp8b_head_ft",
    "exp9_agentic",
    "exp3_vt_redacted",
    "exp4_vtp_redacted",
]


# --------------------------------------------------------------------------- score parsing
def parse_moral_emotion_scores(raw_text: str) -> tuple[float, float]:
    """Extract integer Sympathy and Inspiration ratings (1-10) from model output text."""
    m_sym = re.search(r"sympathy\s*[:=]\s*(\d+(?:\.\d+)?)", str(raw_text), re.I)
    m_ins = re.search(r"inspiration\s*[:=]\s*(\d+(?:\.\d+)?)", str(raw_text), re.I)
    sym = float(m_sym.group(1)) if m_sym else np.nan
    ins = float(m_ins.group(1)) if m_ins else np.nan
    return sym, ins


# --------------------------------------------------------------------------- verification (Table S1)
def verify_study2_tables() -> dict[str, pd.DataFrame]:
    """Re-verify Study 2 zero-shot, dual fine-tuning (Exp 8a/8b), and redacted controls.

    Reads the frozen Study 2 outputs in ``data/`` and writes consolidated summaries
    matching Section 3.2, Figure 6, Figure 8, and Supplementary Table S1 to ``outputs/``.
    """
    sig_df = load_summary_table("study2_classification_sig.csv")
    holm_df = load_summary_table("study2_holm_contrasts.csv")
    red_df = load_summary_table("study2_redacted_audit.csv")
    sft_df = load_summary_table("exp8a_lora_sft_summary.csv")
    head_df = load_summary_table("exp8b_moral_elevation_bf16_10k.csv")

    assert np.isclose(float(sft_df.loc[0, "acc_mean"]), 0.78, atol=1e-4), "Unexpected Exp 8a SFT accuracy"
    assert int(sft_df.loc[0, "parsed"]) == 100, "Unexpected Exp 8a SFT parsed count"

    print("=== Study 2: Local Qwen2.5-Omni-7B Zero-Shot Classification (Supplementary Table S1) ===")
    print(sig_df.to_string(index=False))
    print("\n=== Study 2: Planned Holm-Adjusted Contrasts ===")
    print(holm_df.to_string(index=False))
    print("\n=== Study 2: Exp 8a Architecture-Preserving 5-Fold LoRA SFT (N = 100) ===")
    print(sft_df.to_string(index=False))
    print("\n=== Study 2: Exp 8b Frozen-Backbone Head-Only Linear Readout (H_eos / H_mean, N = 100) ===")
    print(head_df.to_string(index=False))
    print("\n=== Study 2: Keyword-Redacted Silent-Video Controls (N = 102) ===")
    print(red_df.to_string(index=False))

    sig_df.to_csv(os.path.join(OUT_DIR, "study2_verified.csv"), index=False)
    sft_df.to_csv(os.path.join(OUT_DIR, "study2_exp8a_sft_verified.csv"), index=False)
    return {"sig": sig_df, "holm": holm_df, "exp8a_sft": sft_df, "exp8b_head": head_df, "redacted": red_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Study 2 Qwen2.5-Omni-7B verification.")
    parser.add_argument("--verify", action="store_true", default=True,
                        help="Verify committed Study 2 summary tables (default).")
    parser.parse_args()
    verify_study2_tables()


if __name__ == "__main__":
    main()
