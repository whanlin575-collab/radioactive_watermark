from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def latest_summary(project_root: Path) -> Path:
    runs = sorted((project_root / "results" / "multibit_sota").glob("*/table_ready_summary.json"))
    if not runs:
        raise FileNotFoundError("No table_ready_summary.json found under results/multibit_sota/")
    return runs[-1]


def load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def format_bool(v: Any) -> str:
    return "Yes" if bool(v) else "No"


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def make_payload_table(rows: List[Dict[str, Any]]) -> str:
    ordered = sorted(rows, key=lambda r: (r["logical_bits"], r["query_budget"], r["payload_type"], r["case_id"]))
    lines = [
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Case & Type & Logical & Codeword & Queries & BER & Payload & CRC \\",
        r"\midrule",
    ]
    for r in ordered:
        lines.append(
            f"{r['case_id']} & {r['payload_type']} & {r['logical_bits']} & {r['codeword_bits']} & "
            f"{r['query_budget']} & {r['bit_error_rate']:.4f} & {format_bool(r['payload_recovered'])} & "
            f"{format_bool(r['crc_valid'])} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def make_attribution_table(rows: List[Dict[str, Any]]) -> str:
    ordered = sorted(rows, key=lambda r: (r["owners"], r["query_budget"]))
    lines = [
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Owners & Queries & Top-1 & Top-3 & Top-5 & OpenFPR & Margin \\",
        r"\midrule",
    ]
    for r in ordered:
        top3 = r["top3_acc"] if r["top3_acc"] is not None else 0.0
        top5 = r["top5_acc"] if r["top5_acc"] is not None else 0.0
        open_fpr = r["outsider_open_fpr"] if r["outsider_open_fpr"] is not None else 0.0
        margin = r["mean_margin_to_second"] if r["mean_margin_to_second"] is not None else 0.0
        lines.append(
            f"{r['owners']} & {r['query_budget']} & {r['top1_acc']:.4f} & "
            f"{top3:.4f} & {top5:.4f} & {open_fpr:.4f} & {margin:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def make_baseline_tier_table(registry: Dict[str, Any]) -> str:
    lines = [
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Method & Tier & Status \\",
        r"\midrule",
    ]
    for tier, methods in registry.get("tiers", {}).items():
        for method, meta in methods.items():
            lines.append(f"{method} & {tier.replace('_', ' ')} & {meta.get('status', 'unknown')} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    return "\n".join(lines) + "\n"


def main() -> None:
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Generate LaTeX tables from multibit SOTA summary JSON")
    parser.add_argument("--summary-json", default=None)
    parser.add_argument("--output-dir", default=str(project_root / "results" / "tables"))
    args = parser.parse_args()

    summary_path = Path(args.summary_json).resolve() if args.summary_json else latest_summary(project_root)
    summary = load_json(summary_path)
    out_dir = Path(args.output_dir).resolve()

    write_text(out_dir / "payload_table.tex", make_payload_table(summary.get("payload_table", [])))
    write_text(out_dir / "attribution_table.tex", make_attribution_table(summary.get("attribution_table", [])))
    write_text(out_dir / "baseline_tiers.tex", make_baseline_tier_table(summary.get("baseline_registry", {})))

    manifest = {
        "summary_json": str(summary_path),
        "output_dir": str(out_dir),
        "tables": [
            "payload_table.tex",
            "attribution_table.tex",
            "baseline_tiers.tex",
        ],
    }
    write_text(out_dir / "table_manifest.json", json.dumps(manifest, indent=2, ensure_ascii=False))
    print(f"[DONE] Wrote tables to {out_dir}")


if __name__ == "__main__":
    main()
