from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


EPS = "<eps>"


def _sniff_dialect(sample: str) -> csv.Dialect:
    sniffer = csv.Sniffer()
    try:
        return sniffer.sniff(sample, delimiters=["\t", ",", ";", "|"])
    except Exception:  # noqa: BLE001
        return csv.excel_tab


def read_rows(path: Path) -> Tuple[List[str], List[Dict[str, str]]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    sample = text[: 64 * 1024]
    dialect = _sniff_dialect(sample)
    reader = csv.DictReader(text.splitlines(), dialect=dialect)
    if reader.fieldnames is None:
        raise ValueError("No header found in input file")

    fieldnames = [f.strip().lstrip("\ufeff") for f in reader.fieldnames]
    reader.fieldnames = fieldnames

    rows: List[Dict[str, str]] = []
    for row in reader:
        normalized = {k.strip().lstrip("\ufeff"): (v or "").strip() for k, v in row.items() if k is not None}
        rows.append(normalized)

    return fieldnames, rows


def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = text.replace("।", " ")
    text = re.sub(r"[\.,!?;:\"'`~\-\(\)\[\]{}<>_/\\]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    norm = normalize_text(text)
    return norm.split() if norm else []


def edit_distance_tokens(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

    return dp[n][m]


def align_tokens(a: Sequence[str], b: Sequence[str]) -> List[Tuple[str, str]]:
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt: List[List[str]] = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "U"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "L"

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub_cost = 0 if a[i - 1] == b[j - 1] else 1
            choices = [
                (dp[i - 1][j] + 1, "U"),
                (dp[i][j - 1] + 1, "L"),
                (dp[i - 1][j - 1] + sub_cost, "D"),
            ]
            dp[i][j], bt[i][j] = min(choices, key=lambda x: x[0])

    out: List[Tuple[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == "D":
            out.append((a[i - 1], b[j - 1]))
            i -= 1
            j -= 1
        elif move == "U":
            out.append((a[i - 1], EPS))
            i -= 1
        elif move == "L":
            out.append((EPS, b[j - 1]))
            j -= 1
        else:
            if i > 0:
                out.append((a[i - 1], EPS))
                i -= 1
            elif j > 0:
                out.append((EPS, b[j - 1]))
                j -= 1

    out.reverse()
    return out


def wer(ref_tokens: Sequence[str], hyp_tokens: Sequence[str]) -> float:
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return edit_distance_tokens(ref_tokens, hyp_tokens) / len(ref_tokens)


def build_confnet_consensus(hypotheses: List[List[str]]) -> List[str]:
    if not hypotheses:
        return []
    if len(hypotheses) == 1:
        return hypotheses[0]

    pivot = hypotheses[0]
    n_models = len(hypotheses)

    pos_votes: List[Counter[str]] = [Counter({tok: 1}) for tok in pivot]
    gap_votes: List[Counter[str]] = [Counter() for _ in range(len(pivot) + 1)]

    for hyp in hypotheses[1:]:
        aligned = align_tokens(pivot, hyp)
        i = 0
        for a_tok, b_tok in aligned:
            if a_tok != EPS and b_tok != EPS:
                pos_votes[i][b_tok] += 1
                i += 1
            elif a_tok != EPS and b_tok == EPS:
                pos_votes[i][EPS] += 1
                i += 1
            elif a_tok == EPS and b_tok != EPS:
                gap_votes[i][b_tok] += 1

    consensus: List[str] = []
    ins_threshold = math.ceil(n_models / 2)

    for i in range(len(pivot)):
        if gap_votes[i]:
            gap_tok, gap_count = gap_votes[i].most_common(1)[0]
            if gap_count >= ins_threshold:
                consensus.append(gap_tok)

        tok, _ = pos_votes[i].most_common(1)[0]
        if tok != EPS:
            consensus.append(tok)

    if gap_votes[len(pivot)]:
        gap_tok, gap_count = gap_votes[len(pivot)].most_common(1)[0]
        if gap_count >= ins_threshold:
            consensus.append(gap_tok)

    return consensus


def detect_model_columns(fieldnames: Iterable[str], ref_col: str, url_col: str) -> List[str]:
    model_cols = []
    for f in fieldnames:
        if f in {ref_col, url_col}:
            continue
        if f.lower().startswith("model"):
            model_cols.append(f)
    return model_cols


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate per-model WER and lattice consensus WER from multi-model ASR outputs")
    p.add_argument("--input", type=Path, required=True, help="Path to CSV/TSV table with Human + model columns")
    p.add_argument("--ref-col", type=str, default="Human", help="Reference transcript column")
    p.add_argument("--url-col", type=str, default="segment_url_link", help="Segment URL column")
    p.add_argument("--models", nargs="*", default=None, help="Optional explicit model columns")
    p.add_argument("--out-json", type=Path, default=Path("reports/lattice_eval_summary.json"), help="Summary JSON output")
    args = p.parse_args()

    fieldnames, rows = read_rows(args.input)
    if not rows:
        raise ValueError("Input file has no data rows")
    if args.ref_col not in fieldnames:
        raise ValueError(f"Reference column not found: {args.ref_col}")

    model_cols = args.models if args.models else detect_model_columns(fieldnames, args.ref_col, args.url_col)
    if not model_cols:
        raise ValueError("No model columns found. Use --models or columns named like 'Model X'.")

    valid_rows = []
    for row in rows:
        ref = row.get(args.ref_col, "").strip()
        if not ref:
            continue
        valid_rows.append(row)

    if not valid_rows:
        raise ValueError("No rows with non-empty reference transcripts")

    model_dist_sum: Dict[str, int] = {m: 0 for m in model_cols}
    model_ref_words: Dict[str, int] = {m: 0 for m in model_cols}
    lattice_dist_sum = 0
    lattice_ref_words = 0

    for row in valid_rows:
        ref_toks = tokenize(row.get(args.ref_col, ""))
        if not ref_toks:
            continue

        hyp_tokens_list: List[List[str]] = []
        for m in model_cols:
            hyp_toks = tokenize(row.get(m, ""))
            hyp_tokens_list.append(hyp_toks)
            model_dist_sum[m] += edit_distance_tokens(ref_toks, hyp_toks)
            model_ref_words[m] += len(ref_toks)

        consensus = build_confnet_consensus(hyp_tokens_list)
        lattice_dist_sum += edit_distance_tokens(ref_toks, consensus)
        lattice_ref_words += len(ref_toks)

    summary = {
        "input": str(args.input),
        "n_rows": len(valid_rows),
        "reference_column": args.ref_col,
        "model_columns": model_cols,
        "wer": {},
    }

    for m in model_cols:
        denom = model_ref_words[m] if model_ref_words[m] > 0 else 1
        summary["wer"][m] = model_dist_sum[m] / denom

    lattice_wer = lattice_dist_sum / (lattice_ref_words if lattice_ref_words > 0 else 1)
    summary["wer"]["LatticeConsensus"] = lattice_wer

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Rows evaluated: {len(valid_rows)}")
    for m in model_cols:
        print(f"{m}: {summary['wer'][m]:.4f}")
    print(f"LatticeConsensus: {lattice_wer:.4f}")
    print(f"Saved summary: {args.out_json}")


if __name__ == "__main__":
    main()
