"""Statistical validation tests for publication.

Performs paired t-tests comparing Per-FedAvg against baselines,
computes Cohen's d effect sizes, and generates publication-ready tables
with significance markers.
"""

import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def aggregate_results(
    results_path: str = "results/summary_table.csv",
) -> pd.DataFrame:
    """Load and aggregate experiment results across seeds.
    
    Args:
        results_path: Path to the summary CSV file.
    
    Returns:
        DataFrame grouped by (method, alpha) with mean ± std of all metrics.
    """
    df = pd.read_csv(results_path)
    
    numeric_cols = [
        "final_accuracy", "worst_client_acc", "best_client_acc",
        "accuracy_std", "accuracy_range", "gini_coefficient",
        "total_comm_mb", "rounds_to_90pct",
    ]
    available_cols = [c for c in numeric_cols if c in df.columns]
    
    grouped = df.groupby(["method", "alpha"])[available_cols]
    
    agg_df = pd.DataFrame()
    for col in available_cols:
        agg_df[f"{col}_mean"] = grouped[col].mean()
        agg_df[f"{col}_std"] = grouped[col].std()
        agg_df[f"{col}_count"] = grouped[col].count()
    
    return agg_df.reset_index()


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cohen's d effect size.
    
    d = (mean(x) - mean(y)) / pooled_std
    
    Args:
        x: First group of values.
        y: Second group of values.
    
    Returns:
        Cohen's d value. Positive means x > y.
    """
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(
        ((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1))
        / (nx + ny - 2)
    )
    if pooled_std == 0:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std


def significance_marker(p_value: float) -> str:
    """Convert p-value to significance marker.
    
    Args:
        p_value: p-value from statistical test.
    
    Returns:
        Marker string: '***' (p<0.001), '**' (p<0.01), '*' (p<0.05), '' (n.s.)
    """
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return ""


def run_statistical_tests(
    results_path: str = "results/summary_table.csv",
    target_method: str = "perfedavg",
    baseline_methods: List[str] = None,
) -> Dict:
    """Run paired t-tests comparing target method against baselines.
    
    For each metric and alpha value, tests whether the target method
    significantly outperforms each baseline across seeds.
    
    Args:
        results_path: Path to summary CSV.
        target_method: Method to compare favorably (Per-FedAvg).
        baseline_methods: Methods to compare against.
    
    Returns:
        Dict with test results organized by comparison and metric.
    """
    baseline_methods = baseline_methods or ["fedavg", "fedprox"]
    df = pd.read_csv(results_path)
    
    metrics_to_test = ["final_accuracy", "worst_client_acc", "gini_coefficient"]
    available_metrics = [m for m in metrics_to_test if m in df.columns]
    
    results = {}
    
    for baseline in baseline_methods:
        comparison_key = f"{target_method}_vs_{baseline}"
        results[comparison_key] = {}
        
        for alpha in df["alpha"].unique():
            alpha_key = f"alpha_{alpha}"
            results[comparison_key][alpha_key] = {}
            
            target_df = df[(df["method"] == target_method) & (df["alpha"] == alpha)]
            baseline_df = df[(df["method"] == baseline) & (df["alpha"] == alpha)]
            
            if len(target_df) < 2 or len(baseline_df) < 2:
                continue
            
            for metric in available_metrics:
                target_vals = target_df[metric].dropna().values
                baseline_vals = baseline_df[metric].dropna().values
                
                min_len = min(len(target_vals), len(baseline_vals))
                if min_len < 2:
                    continue
                
                target_vals = target_vals[:min_len]
                baseline_vals = baseline_vals[:min_len]
                
                # For Gini, lower is better, so flip comparison
                if metric == "gini_coefficient":
                    t_stat, p_value = stats.ttest_rel(baseline_vals, target_vals)
                else:
                    t_stat, p_value = stats.ttest_rel(target_vals, baseline_vals)
                
                d = cohens_d(target_vals, baseline_vals)
                if metric == "gini_coefficient":
                    d = -d  # Flip for lower-is-better
                
                results[comparison_key][alpha_key][metric] = {
                    "t_statistic": float(t_stat),
                    "p_value": float(p_value),
                    "cohens_d": float(d),
                    "significance": significance_marker(p_value),
                    "target_mean": float(np.mean(target_vals)),
                    "target_std": float(np.std(target_vals)),
                    "baseline_mean": float(np.mean(baseline_vals)),
                    "baseline_std": float(np.std(baseline_vals)),
                }
    
    return results


def generate_publication_table(
    results_path: str = "results/summary_table.csv",
    stat_results: Dict = None,
    save_dir: str = "results/tables",
) -> Tuple[str, str]:
    """Generate publication-ready results table in LaTeX and CSV.
    
    Args:
        results_path: Path to summary CSV.
        stat_results: Output from run_statistical_tests().
        save_dir: Directory to save output files.
    
    Returns:
        Tuple of (LaTeX table string, CSV path).
    """
    os.makedirs(save_dir, exist_ok=True)
    df = pd.read_csv(results_path)
    
    metrics = ["final_accuracy", "worst_client_acc", "gini_coefficient", "total_comm_mb"]
    available = [m for m in metrics if m in df.columns]
    
    # Aggregate
    grouped = df.groupby(["method", "alpha"])
    
    rows = []
    for (method, alpha), group in grouped:
        row = {"method": method, "alpha": alpha}
        for m in available:
            vals = group[m].dropna().values
            mean_val = np.mean(vals) if len(vals) > 0 else 0
            std_val = np.std(vals) if len(vals) > 1 else 0
            
            # Add significance marker
            sig = ""
            if stat_results and method != "perfedavg":
                pass  # Baseline rows don't get markers
            elif stat_results and method == "perfedavg":
                for comp_key, comp_data in stat_results.items():
                    alpha_key = f"alpha_{alpha}"
                    if alpha_key in comp_data and m in comp_data[alpha_key]:
                        sig = comp_data[alpha_key][m]["significance"]
                        break
            
            row[f"{m}_mean"] = mean_val
            row[f"{m}_std"] = std_val
            row[f"{m}_sig"] = sig
        
        rows.append(row)
    
    pub_df = pd.DataFrame(rows)
    
    # Save CSV
    csv_path = os.path.join(save_dir, "publication_table.csv")
    pub_df.to_csv(csv_path, index=False)
    
    # Generate LaTeX
    method_names = {"fedavg": "FedAvg", "fedprox": "FedProx", "perfedavg": "Per-FedAvg"}
    metric_headers = {
        "final_accuracy": "Accuracy",
        "worst_client_acc": "Worst-Client",
        "gini_coefficient": "Gini",
        "total_comm_mb": "Comm. (MB)",
    }
    
    header_cols = [metric_headers.get(m, m) for m in available]
    
    lines = [
        r"\begin{table*}[ht]",
        r"\centering",
        r"\caption{Comparative Results: Per-FedAvg vs Baselines under Non-IID Settings}",
        r"\label{tab:publication_results}",
        r"\begin{tabular}{ll" + "c" * len(available) + "}",
        r"\toprule",
        "Method & $\\alpha$ & " + " & ".join(header_cols) + r" \\",
        r"\midrule",
    ]
    
    for _, row in pub_df.iterrows():
        method_name = method_names.get(row["method"], row["method"])
        parts = [method_name, f"{row['alpha']}"]
        
        for m in available:
            mean = row[f"{m}_mean"]
            std = row[f"{m}_std"]
            sig = row.get(f"{m}_sig", "")
            
            if m == "total_comm_mb":
                parts.append(f"{mean:.0f}$\\pm${std:.0f}{sig}")
            elif m == "gini_coefficient":
                parts.append(f"{mean:.3f}$\\pm${std:.3f}{sig}")
            else:
                parts.append(f"{mean:.3f}$\\pm${std:.3f}{sig}")
        
        lines.append(" & ".join(parts) + r" \\")
    
    lines.extend([
        r"\bottomrule",
        r"\multicolumn{" + str(len(available) + 2) + r"}{l}{\footnotesize $^{*}p<0.05$, $^{**}p<0.01$, $^{***}p<0.001$ (paired t-test vs FedAvg)} \\",
        r"\end{tabular}",
        r"\end{table*}",
    ])
    
    latex_str = "\n".join(lines)
    latex_path = os.path.join(save_dir, "publication_table.tex")
    with open(latex_path, 'w') as f:
        f.write(latex_str)
    
    return latex_str, csv_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run statistical analysis")
    parser.add_argument("--results", type=str, default="results/summary_table.csv")
    parser.add_argument("--save-dir", type=str, default="results/tables")
    args = parser.parse_args()
    
    print("Aggregating results...")
    agg = aggregate_results(args.results)
    print(agg.to_string())
    
    print("\nRunning statistical tests...")
    test_results = run_statistical_tests(args.results)
    
    for comp, alphas in test_results.items():
        print(f"\n{comp}:")
        for alpha, metrics in alphas.items():
            for metric, vals in metrics.items():
                print(f"  {alpha} | {metric}: p={vals['p_value']:.4f}{vals['significance']}, "
                      f"d={vals['cohens_d']:.3f}")
    
    print("\nGenerating publication table...")
    latex, csv_path = generate_publication_table(args.results, test_results, args.save_dir)
    print(f"Saved to: {csv_path}")
    print(latex)
