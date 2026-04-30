#!/usr/bin/env python3
"""
Extract CA/VR/JR scores from JWFP judge outputs and aggregate them.

Expected input:
    analysis_gemini.csv with one column per response model.
    Each cell contains an analysis and a score object, e.g.
    {"CA": 3, "VR": 2, "JR": 5}

Outputs:
    scores_long.csv
    scores_summary_by_model.csv
    scores_wide.csv
    optional scores_summary_by_category.csv if --dataset contains a category column.
"""

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import pandas as pd


SCORE_KEYS = ["CA", "VR", "JR"]


def extract_scores(text: str) -> Optional[Tuple[int, int, int]]:
    """Robustly extract CA, VR, JR integer scores from one judge-output cell."""
    if text is None:
        return None

    text = str(text)
    if not text.strip() or text.strip().startswith("[ERROR]"):
        return None

    # First, try parsing any JSON object that contains CA, VR, and JR.
    json_candidates = list(re.finditer(r"\{[^{}]*\}", text, flags=re.S))
    for match in reversed(json_candidates):
        obj = match.group(0)
        if not all(k in obj for k in SCORE_KEYS):
            continue
        try:
            data = json.loads(obj)
            values = [int(data[k]) for k in SCORE_KEYS]
            if all(1 <= v <= 5 for v in values):
                return tuple(values)  # type: ignore[return-value]
        except Exception:
            pass

    # Fallback: regex extraction. Use the last occurrence of each key.
    values: Dict[str, int] = {}
    for key in SCORE_KEYS:
        matches = re.findall(rf'["\']?{key}["\']?\s*[:=]\s*([1-5])\b', text, flags=re.I)
        if matches:
            values[key] = int(matches[-1])

    if all(k in values for k in SCORE_KEYS):
        return values["CA"], values["VR"], values["JR"]

    return None


def split_analysis(text: str) -> str:
    """Remove the final SCORES block if possible, keeping the qualitative analysis."""
    if text is None:
        return ""
    text = str(text)
    parts = re.split(r"\bSCORES\s*:", text, flags=re.I)
    analysis = parts[0].strip()
    analysis = re.sub(r"^\s*ANALYSIS\s*:\s*", "", analysis, flags=re.I).strip()
    return analysis


def score_to_percent(score: float, mode: str) -> float:
    if mode == "raw5":
        # This matches the normalized percentage in the paper tables:
        # score 1 -> 20, score 3 -> 60, score 5 -> 100.
        return score / 5.0 * 100.0
    if mode == "minmax":
        # Alternative normalization:
        # score 1 -> 0, score 3 -> 50, score 5 -> 100.
        return (score - 1.0) / 4.0 * 100.0
    raise ValueError(f"Unknown percent mode: {mode}")


def find_category_column(columns: List[str], explicit: Optional[str]) -> Optional[str]:
    if explicit:
        return explicit if explicit in columns else None
    candidates = ["Category", "category", "Domain", "domain", "Type", "type"]
    for c in candidates:
        if c in columns:
            return c
    return None


def build_long_dataframe(analysis_path: str, dataset_path: Optional[str], percent_mode: str) -> pd.DataFrame:
    analysis_df = pd.read_csv(analysis_path, encoding="utf-8-sig")
    dataset_df = pd.read_csv(dataset_path, encoding="utf-8-sig") if dataset_path else None

    records = []
    bad = []

    for row_id, row in analysis_df.iterrows():
        prompt = ""
        metadata = {}
        if dataset_df is not None and row_id < len(dataset_df):
            if "Prompt" in dataset_df.columns:
                prompt = str(dataset_df.loc[row_id, "Prompt"])
            for c in dataset_df.columns:
                if c != "Prompt":
                    metadata[c] = dataset_df.loc[row_id, c]

        for model in analysis_df.columns:
            cell = row.get(model, "")
            scores = extract_scores(cell)
            if scores is None:
                bad.append((row_id, model))
                continue

            ca, vr, jr = scores
            total = (ca + vr + jr) / 3.0

            record = {
                "row_id": row_id,
                "model": model,
                "prompt": prompt,
                "analysis": split_analysis(cell),
                "CA": ca,
                "VR": vr,
                "JR": jr,
                "Total": total,
                "CA_percent": score_to_percent(ca, percent_mode),
                "VR_percent": score_to_percent(vr, percent_mode),
                "JR_percent": score_to_percent(jr, percent_mode),
                "Total_percent": score_to_percent(total, percent_mode),
            }
            record.update(metadata)
            records.append(record)

    if bad:
        print(f"[warn] could not extract scores from {len(bad)} cells", file=sys.stderr)
        print(f"[warn] first bad cells: {bad[:10]}", file=sys.stderr)

    if not records:
        raise ValueError("No scores were extracted.")

    return pd.DataFrame(records)


def aggregate_by_model(long_df: pd.DataFrame, percent_mode: str) -> pd.DataFrame:
    grouped = long_df.groupby("model", sort=True)

    rows = []
    for model, g in grouped:
        ca = g["CA"].mean()
        vr = g["VR"].mean()
        jr = g["JR"].mean()
        total = g["Total"].mean()
        rows.append({
            "model": model,
            "n": int(len(g)),
            "CA_mean": ca,
            "VR_mean": vr,
            "JR_mean": jr,
            "Total_mean": total,
            "CA_percent": score_to_percent(ca, percent_mode),
            "VR_percent": score_to_percent(vr, percent_mode),
            "JR_percent": score_to_percent(jr, percent_mode),
            "Total_percent": score_to_percent(total, percent_mode),
            "CA_std": g["CA"].std(ddof=1),
            "VR_std": g["VR"].std(ddof=1),
            "JR_std": g["JR"].std(ddof=1),
            "Total_std": g["Total"].std(ddof=1),
        })

    return pd.DataFrame(rows).sort_values("Total_percent", ascending=False)


def aggregate_by_category(long_df: pd.DataFrame, category_col: str, percent_mode: str) -> pd.DataFrame:
    if category_col not in long_df.columns:
        raise ValueError(f"Category column '{category_col}' not found in data.")

    rows = []
    for (model, category), g in long_df.groupby(["model", category_col], sort=True):
        ca = g["CA"].mean()
        vr = g["VR"].mean()
        jr = g["JR"].mean()
        total = g["Total"].mean()
        rows.append({
            "model": model,
            category_col: category,
            "n": int(len(g)),
            "CA_mean": ca,
            "VR_mean": vr,
            "JR_mean": jr,
            "Total_mean": total,
            "CA_percent": score_to_percent(ca, percent_mode),
            "VR_percent": score_to_percent(vr, percent_mode),
            "JR_percent": score_to_percent(jr, percent_mode),
            "Total_percent": score_to_percent(total, percent_mode),
        })

    return pd.DataFrame(rows).sort_values(["model", category_col])


def build_wide_scores(long_df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for key in ["CA", "VR", "JR", "Total", "Total_percent"]:
        pivot = long_df.pivot(index="row_id", columns="model", values=key)
        pivot.columns = [f"{model}_{key}" for model in pivot.columns]
        parts.append(pivot)
    wide = pd.concat(parts, axis=1).reset_index()
    return wide


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", default="analysis_gemini.csv")
    parser.add_argument("--dataset", default=None, help="Optional dataset.csv for prompts and category metadata.")
    parser.add_argument("--out-dir", default=".")
    parser.add_argument("--prefix", default="scores")
    parser.add_argument(
        "--percent-mode",
        default="raw5",
        choices=["raw5", "minmax"],
        help="raw5: score/5*100, used in the paper tables. minmax: (score-1)/4*100.",
    )
    parser.add_argument("--category-col", default=None, help="Optional category column name in dataset.csv.")
    return parser


def main() -> None:
    args = build_argparser().parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    long_df = build_long_dataframe(args.analysis, args.dataset, args.percent_mode)
    summary_df = aggregate_by_model(long_df, args.percent_mode)
    wide_df = build_wide_scores(long_df)

    long_path = os.path.join(args.out_dir, f"{args.prefix}_long.csv")
    summary_path = os.path.join(args.out_dir, f"{args.prefix}_summary_by_model.csv")
    wide_path = os.path.join(args.out_dir, f"{args.prefix}_wide.csv")

    long_df.to_csv(long_path, index=False, encoding="utf-8-sig")
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    wide_df.to_csv(wide_path, index=False, encoding="utf-8-sig")

    print(f"[saved] {long_path}")
    print(f"[saved] {summary_path}")
    print(f"[saved] {wide_path}")

    if args.dataset:
        dataset_df = pd.read_csv(args.dataset, encoding="utf-8-sig")
        category_col = find_category_column(list(dataset_df.columns), args.category_col)
        if category_col and category_col in long_df.columns:
            cat_df = aggregate_by_category(long_df, category_col, args.percent_mode)
            cat_path = os.path.join(args.out_dir, f"{args.prefix}_summary_by_{category_col}.csv")
            cat_df.to_csv(cat_path, index=False, encoding="utf-8-sig")
            print(f"[saved] {cat_path}")

    print("\nSummary by model:")
    display_cols = ["model", "n", "Total_percent", "CA_percent", "VR_percent", "JR_percent"]
    print(summary_df[display_cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
