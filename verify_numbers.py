#!/usr/bin/env python3
"""Check that the result files still hold the numbers the paper reports.

Every entry below is a number that appears in the manuscript, together with the file and the JSON
path it was read from. Re-running an analysis script overwrites its result file, so this is what
catches a re-run that no longer reproduces the published value.

    python verify_numbers.py
"""
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def g(obj, path):
    for k in path.split("/"):
        obj = obj[int(k)] if isinstance(obj, list) else obj[k]
    return obj


# file, JSON path, published value, what it is
PUBLISHED = [
    ('paper_stats.json', 'singles_hi_impact/after_density/auc', '0.758', 'axis AUC'),
    ('paper_stats.json', 'singles_hi_impact/own citations (within-year pct)/auc', '0.635', 'citations AUC'),
    ('paper_stats.json', 'models_hi_impact/PURE-4 (LOFO logistic)/auc', '0.640', 'trained PURE-4'),
    ('paper_stats.json', 'models_hi_impact/FULL-9 (LOFO logistic)/auc', '0.664', 'trained FULL-9'),
    ('paper_stats.json', 'thresholds/originator_v1', '0.772', 'originator threshold'),
    ('ablation_encoders_api.json', 'models/text-embedding-3-large/auc', '0.740', '3-large AUC'),
    ('ablation_encoders_api.json', 'models/text-embedding-3-large/spearman_with_openai', '0.844', '3-large rho'),
    ('ablation_encoders_api.json', 'models/text-embedding-3-small/auc', '0.746', '3-small rerun AUC'),
    ('ablation_encoders_local.json', 'models/all-MiniLM-L6-v2/auc', '0.679', 'MiniLM AUC'),
    ('ablation_encoders_local.json', 'models/SciNCL/auc', '0.635', 'SciNCL AUC'),
    ('ablation_encoders_local.json', 'models/SPECTER/auc', '0.512', 'SPECTER AUC'),
    ('ablation_encoders_local.json', 'models/SPECTER/spearman_with_openai', '0.255', 'SPECTER rho'),
    ('centrality_controls.json', 'q1_control_aucs/C1 contemporaneous centrality/auc', '0.693', 'contemporaneous centrality'),
    ('centrality_controls.json', 'q1_control_aucs/C2 FUTURE centrality (y+3..y+5)/auc', '0.723', 'future centrality'),
    ('centrality_controls.json', 'q1_control_aucs/C3 drift toward future centre/auc', '0.553', 'centrality drift'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_on_C1_C2/auc', '0.607', 'linear residual on both'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_nonparametric_grid/auc', '0.692', 'grid residual on both'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_on_C1_only/auc', '0.638', 'linear residual on contemporaneous'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_grid_on_C1_only/auc', '0.711', 'grid residual on contemporaneous'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_grid_on_C2_only/auc', '0.693', 'grid residual on future'),
    ('centrality_controls.json', 'q3_residual_key_test/auc_residual_on_C2_only/auc', '0.609', 'linear residual on future'),
    ('centrality_controls.json', 'q4_logistic_lofo/C1+C2 (pure centrality)/auc', '0.678', 'trained on centrality alone'),
    ('centrality_controls.json', 'q4_logistic_lofo/C1+C2+after_density/auc', '0.700', 'trained, axis added'),
    ('centrality_controls.json', 'q2_correlations/rC2/spearman', '0.589', 'corpus rho with future centrality'),
    ('centrality_controls.json', 'robustness_full_future_window_yr<=2021/after_density/auc', '0.765', 'yr<=2021 axis'),
    ('centrality_controls.json', 'robustness_full_future_window_yr<=2021/residual_nonparametric/auc', '0.718', 'yr<=2021 grid residual'),
    ('robustness_grid.json', 'task_a/summary/full_cross_product/min', '0.656', 'grid min'),
    ('robustness_grid.json', 'task_a/summary/full_cross_product/max', '0.778', 'grid max'),
    ('robustness_grid.json', 'task_a/summary/full_cross_product/median', '0.744', 'grid median'),
    ('robustness_grid.json', 'task_b/windows/0/auc_truncated', '0.664', 'W=1 AUC'),
    ('robustness_grid.json', 'task_b/windows/1/auc_truncated', '0.725', 'W=2 AUC'),
    ('robustness_grid.json', 'task_b/windows/2/auc_truncated', '0.731', 'W=3 AUC'),
    ('robustness_grid.json', 'task_b/windows/3/auc_truncated', '0.730', 'W=5 AUC'),
    ('disruption_index.json', 'auc/with_references/DI1_nok/auc', '0.473', 'CD with refs'),
    ('disruption_index.json', 'auc/all/DI1_nok/auc', '0.622', 'CD all'),
    ('baselines_delta.json', 'r_kelly_forward/delta_vs_after_density', '0.118', 'Kelly fwd delta'),
    ('baselines_delta.json', 'r_arts_reuse_per_term/delta_vs_after_density', '0.041', 'Arts delta'),
    ('citation_frames_eval.json', 'E_gold_agreement/citer_orig_rate_citers>=10/auc', '0.838', 'frames vs nominations'),
    ('citation_frames_eval.json', 'E_gold_agreement/axis_on_same_subset/auc', '0.794', 'axis on framed subset'),
    ('citation_frames_eval.json', 'E_gold_agreement/citations_on_same_subset/auc', '0.650', 'citations on framed subset'),
    ('citation_frames_eval.json', 'E_gold_agreement/spearman_frames_vs_axis', '0.341', 'rho frames vs axis'),
    ('citation_frames_eval.json', 'A_within_field_year/after_density/auc', '0.569', 'within field-year axis'),
    ('citation_frames_eval.json', 'A_within_field_year/citation_count/auc', '0.455', 'within field-year citations'),
    ('citation_frames_eval.json', 'D_attenuation/1/auc', '0.576', 'frame standard, >=10 citers'),
    ('citation_frames_eval.json', 'D_attenuation/1/citations', '0.459', 'citations, >=10 citers'),
    ('citation_frames_eval.json', 'D_attenuation/5/auc', '0.628', 'frame standard, >=80 citers'),
    ('citation_frames_eval.json', 'C_subgroups/topic/cs.LG/auc', '0.625', 'frame standard cs.LG'),
    ('citation_frames_eval.json', 'C_subgroups/topic/cs.CV/auc', '0.529', 'frame standard cs.CV'),
    ('cells_frames.json', 'cells/conceptual earthquake/precision', '0.558', 'cell CE precision'),
    ('cells_frames.json', 'cells/conceptual earthquake/recall', '0.496', 'cell CE recall'),
    ('cells_frames.json', 'cells/conceptual earthquake/f1', '0.525', 'cell CE F1'),
    ('cells_frames.json', 'cells/popular derivative/precision', '0.546', 'cell PD precision'),
    ('cells_frames.json', 'cells/popular derivative/recall', '0.606', 'cell PD recall'),
    ('cells_frames.json', 'cells/popular derivative/f1', '0.575', 'cell PD F1'),
    ('citation_frames.json', 'n_links', '529,323', 'resolved links'),
    ('citation_frames.json', 'n_mentions', '626,738', 'in-text mentions'),
    ('citation_frames_open.json', 'n_links', '2,989,195', 'open links'),
    ('examples.json', 'PyTorch/axis', '0.01', 'PyTorch axis'),
    ('examples.json', 'MobileNetV2/axis', '0.20', 'MobileNetV2 axis'),
    ('examples.json', 'DistilBERT/axis', '0.98', 'DistilBERT axis'),
    ('examples.json', 'ALBERT/axis', '0.93', 'ALBERT axis'),
    ('examples.json', 'EfficientNet/axis', '0.45', 'EfficientNet axis'),
    ('examples.json', 'OpenAI Gym/axis', '0.08', 'OpenAI Gym axis'),
]


def fmt_like(val, want):
    """Format a value the way the manuscript prints it, so the two are comparable."""
    if "," in want:
        return f"{int(val):,}"
    dec = len(want.split(".")[-1]) if "." in want else 0
    return f"{float(val):.{dec}f}"


def main():
    bad, ok, missing = [], 0, []
    for fn, path, want, label in PUBLISHED:
        p = RESULTS / fn
        if not p.exists():
            missing.append(f"{fn} (not in results/)")
            continue
        try:
            got = fmt_like(g(json.loads(p.read_text()), path), want)
        except (KeyError, IndexError, TypeError, ValueError) as e:
            bad.append(f"{label:34} {fn}:{path} unreadable ({e})")
            continue
        if got == want:
            ok += 1
        else:
            bad.append(f"{label:34} {fn}:{path}  published {want}, found {got}")
    print(f"{ok}/{len(PUBLISHED) - len(missing)} published numbers reproduced")
    for m in missing:
        print("  skipped:", m)
    for b in bad:
        print("  MISMATCH:", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
