"""Aggregate ``results/*/summary.json`` into leaderboard tables.

    python -m indic_asr.score --results_dir results            # prints markdown
    python -m indic_asr.score --results_dir results --csv out.csv
"""

from __future__ import annotations

import argparse
import glob
import json
import os

import pandas as pd


def load_results(results_dir: str) -> pd.DataFrame:
    """One row per (model, dataset, subset)."""
    rows = []
    for path in glob.glob(os.path.join(results_dir, "*", "summary.json")):
        with open(path) as f:
            s = json.load(f)
        for dataset, subsets in s.get("results", {}).items():
            for subset, r in subsets.items():
                rows.append(
                    {
                        "model": s.get("model_id") or s["model"],
                        "api": s.get("is_api", False),
                        "dataset": dataset,
                        "subset": subset,
                        "lang": r["lang"],
                        "wer": r["wer"],
                        "cer": r["cer"],
                        "wer_raw": r.get("wer_raw"),
                        "cer_raw": r.get("cer_raw"),
                        "rtfx": r["rtfx"],
                        "num_samples": r["num_samples"],
                    }
                )
    return pd.DataFrame(rows)


def leaderboard(df: pd.DataFrame, dataset: str | None = None, metric: str = "wer") -> pd.DataFrame:
    """Models ranked by macro-average ``metric`` over subsets, with per-subset columns."""
    if df.empty:
        return df
    d = df if dataset is None else df[df["dataset"] == dataset]
    d = d.dropna(subset=[metric])
    wide = d.pivot_table(index="model", columns="subset", values=metric, aggfunc="mean")
    out = pd.DataFrame(index=wide.index)
    out[f"Avg {metric.upper().replace('_', ' ')}"] = wide.mean(axis=1).round(2)
    out["RTFx"] = d.groupby("model")["rtfx"].mean().round(2)
    out = out.join(wide.round(2))
    return out.sort_values(f"Avg {metric.upper().replace('_', ' ')}").reset_index().rename(columns={"model": "Model"})


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default="results")
    p.add_argument("--metric", default="wer", choices=["wer", "cer", "wer_raw", "cer_raw"], help="*_raw = unnormalised text")
    p.add_argument("--csv", default=None)
    args = p.parse_args()
    df = load_results(args.results_dir)
    if df.empty:
        print("No results found.")
        return
    for dataset in sorted(df["dataset"].unique()):
        table = leaderboard(df, dataset, args.metric)
        print(f"\n### {dataset} ({args.metric}, lower is better)\n")
        print(table.to_markdown(index=False) if hasattr(table, "to_markdown") else table.to_string(index=False))
    if args.csv:
        df.to_csv(args.csv, index=False)


if __name__ == "__main__":
    main()
