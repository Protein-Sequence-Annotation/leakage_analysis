#!/usr/bin/env python3
"""Draw one PSALM ROC plot: family* single overlap and double overlap.

Each run scores one checkpoint and writes one figure. Overlay several runs
yourself if you want more than one model on the same axes.

The score thresholds are chosen to match the paper: 1,000 quantile
thresholds from a reservoir sample of the evaluation-set tree scores
(reservoir 500,000, seed 100). The first threshold is the minimum score
and the last threshold is the maximum score.
"""

from __future__ import annotations

import argparse
import json
import pickle
import random
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# Paper ROC uses 1,000 quantile thresholds. Reservoir size and seed match
# the PSALM evaluation scripts that produced those curves.
ROC_N = 1000
RESERVOIR_SIZE = 500_000
ROC_SEED = 100
# plot_dl_roc.py, which draws the leakage ROC, divides by 22,401.
MEAN_FP_DENOMINATOR = 22401.0

Domain = Tuple[str, int, int]
Pred = Tuple[Any, ...]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score one checkpoint and draw one single/double ROC plot."
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Checkpoint directory, model.safetensors, or pytorch_model.bin.",
    )
    parser.add_argument("--fasta", required=True, help="Evaluation FASTA.")
    parser.add_argument("--domain-dict", required=True, help="Ground-truth domain dictionary.")
    parser.add_argument("--negatives-fasta", required=True, help="Negative FASTA used for the false-positive axis.")
    parser.add_argument("--tree-score", required=True, help="Trained CatBoost model, for example score.cbm.")
    parser.add_argument("--clan-map", required=True, help="Pfam to clan map.")
    parser.add_argument(
        "--interpro-map",
        default=None,
        help="Optional InterPro to member-Pfam map. Not used when the domain dictionary uses Pfam accessions.",
    )
    parser.add_argument(
        "--fam-subset",
        default=None,
        help="Optional text file of Pfam accessions. Ground-truth domains outside this set are dropped.",
    )
    parser.add_argument(
        "--fam-subset-famstar",
        action="store_true",
        help="Expand --fam-subset to every Pfam that shares a clan with a listed family.",
    )
    parser.add_argument(
        "--fp-denominator",
        type=float,
        default=MEAN_FP_DENOMINATOR,
        help="Divisor for mean false positives per family. The leakage plot uses 22401.",
    )
    parser.add_argument(
        "--stitch",
        action="store_true",
        help="Stitch partial calls before tree scoring. The leakage scan does not stitch.",
    )
    parser.add_argument(
        "--label-map",
        default=None,
        help="Family label map. Required unless the checkpoint directory already contains label_mapping.json.",
    )
    parser.add_argument(
        "--transitions",
        default=None,
        help="Decoder transitions.json. Required unless the checkpoint directory already contains it.",
    )
    parser.add_argument(
        "--base-model",
        default="facebook/esm2_t33_650M_UR50D",
        help="Base encoder name or directory used with a training checkpoint.",
    )
    parser.add_argument("--output", default="roc_curve", help="Output prefix for the figure and the curve table.")
    parser.add_argument("--device", default=None, help="Torch device, for example cuda or cpu.")
    parser.add_argument("--beam-size", type=int, default=64)
    parser.add_argument(
        "--ylim",
        type=float,
        nargs=2,
        default=(0.0, 1.0),
        metavar=("YMIN", "YMAX"),
        help="Y-axis limits. The leakage overall plot uses 0 to 1.",
    )
    parser.add_argument(
        "--format",
        default="svg",
        choices=["svg", "png", "pdf"],
        help="Figure format. The leakage plotter writes SVG.",
    )
    parser.add_argument("--progress-every", type=int, default=1000)
    return parser.parse_args()


def load_table(path: str) -> Any:
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix in {".pkl", ".pickle"}:
        with file_path.open("rb") as handle:
            return pickle.load(handle)
    if suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    raise ValueError(f"Expected a .pkl, .pickle, or .json file: {path}")


def core_pfam(acc: str) -> str:
    return str(acc).split(".")[0]


def accession(seq_id: str) -> str:
    text = (seq_id or "").strip()
    if "|" in text:
        parts = text.split("|")
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return text


def unwrap_domains(obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict) and isinstance(obj.get("domain_dict"), dict):
        return obj["domain_dict"]
    if isinstance(obj, dict):
        return obj
    raise TypeError("Domain dictionary must be a dict, or a dict with a domain_dict entry.")


def parse_domains(raw: Any) -> List[Domain]:
    domains: List[Domain] = []
    for item in raw or []:
        if item is None:
            continue
        try:
            if isinstance(item, dict):
                acc = str(item.get("pfam") or item.get("ipr") or item.get("accession"))
                start = int(item["start"])
                stop = int(item["stop"] if "stop" in item else item["end"])
            else:
                acc = str(item[0])
                start = int(item[1])
                stop = int(item[2])
        except (TypeError, ValueError, KeyError, IndexError):
            continue
        if acc and acc != "None":
            domains.append((acc, start, stop))
    return domains


def load_domain_dict(path: str) -> Dict[str, List[Domain]]:
    raw = unwrap_domains(load_table(path))
    out: Dict[str, List[Domain]] = {}
    for seq_id, domains in raw.items():
        parsed = parse_domains(domains)
        key = str(seq_id)
        out[key] = parsed
        out.setdefault(accession(key), parsed)
    return out


def lookup_domains(domain_dict: Dict[str, List[Domain]], seq_id: str) -> Optional[List[Domain]]:
    if seq_id in domain_dict:
        return domain_dict[seq_id]
    key = accession(seq_id)
    if key in domain_dict:
        return domain_dict[key]
    return None


def load_clan_map(path: str) -> Dict[str, str]:
    file_path = Path(path)
    if file_path.suffix.lower() in {".pkl", ".pickle", ".json"}:
        raw = load_table(path)
        if not isinstance(raw, dict):
            raise TypeError("Clan map must be a dict of Pfam accession to clan.")
        return {core_pfam(str(pfam)): str(clan) for pfam, clan in raw.items()}
    clans: Dict[str, str] = {}
    with file_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            parts = text.replace(",", "\t").split()
            if len(parts) < 2:
                continue
            clans[core_pfam(parts[0])] = parts[1]
    if not clans:
        raise ValueError(f"No Pfam-to-clan rows in {path}")
    return clans


def load_interpro_map(path: Optional[str]) -> Dict[str, Set[str]]:
    if not path:
        return {}
    raw = load_table(path)
    if not isinstance(raw, dict):
        raise TypeError("InterPro map must be a dict of InterPro accession to member IDs.")
    out: Dict[str, Set[str]] = {}
    for ipr, members in raw.items():
        cores = {
            core_pfam(member)
            for member in members
            if isinstance(member, str) and member.startswith("PF")
        }
        if cores:
            out[str(ipr)] = cores
    return out


def clan_of(pfam: str, fam2clan: Dict[str, str]) -> Optional[str]:
    clan = fam2clan.get(core_pfam(pfam))
    if clan in (None, "", "None"):
        return None
    return clan


def load_fam_subset(path: Optional[str], fam2clan: Dict[str, str], expand_clan: bool) -> Optional[Set[str]]:
    if not path:
        return None
    subset = set()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if text:
                subset.add(core_pfam(text))
    if expand_clan:
        clans = {
            fam2clan[pf]
            for pf in subset
            if fam2clan.get(pf) not in (None, "", "None")
        }
        subset |= {pf for pf, clan in fam2clan.items() if clan in clans}
    return subset


def filter_domains(domains: Sequence[Domain], subset: Optional[Set[str]]) -> List[Domain]:
    if subset is None:
        return list(domains)
    return [dom for dom in domains if core_pfam(dom[0]) in subset]


def decoder_fields(row: Sequence[Any]) -> Optional[Tuple[str, int, int, float, float, float, str]]:
    try:
        n = len(row)
        pfam = str(row[0])
        start = int(row[1])
        stop = int(row[2])
        if n >= 10:
            bits, ratio, bias, status = float(row[4]), float(row[5]), float(row[6]), str(row[7])
        elif n == 9:
            bits, ratio, bias, status = float(row[3]), float(row[4]), float(row[5]), str(row[6])
        elif n == 8:
            bits, ratio, bias, status = float(row[4]), float(row[5]), float(row[6]), str(row[7])
        elif n == 7:
            bits, ratio, bias, status = float(row[3]), float(row[4]), float(row[5]), str(row[6])
        else:
            return None
    except (TypeError, ValueError, IndexError):
        return None
    return (pfam, start, stop, bits, ratio, bias, status)


def score_domain_rows(rows: Sequence[Sequence[Any]], model) -> List[Pred]:
    """Insert tree P(TP) at index 3. Features match the leakage CatBoost scorer."""
    import numpy as np
    from catboost import Pool

    decoded = []
    keep = []
    for i, row in enumerate(rows or []):
        fields = decoder_fields(row)
        if fields is None:
            continue
        decoded.append(fields)
        keep.append(i)
    out: List[Pred] = [tuple(row) for row in rows or []]
    if not decoded:
        return out

    starts = np.array([r[1] for r in decoded], dtype=np.int64)
    stops = np.array([r[2] for r in decoded], dtype=np.int64)
    lengths = (stops - starts + 1).astype(np.int64)
    adjusted = lengths.copy()
    order = np.lexsort((stops, starts))
    has_containment = False
    max_e = -1
    last_s = None
    last_e = None
    for idx in order:
        start_i = int(starts[idx])
        stop_i = int(stops[idx])
        if start_i == last_s and stop_i == last_e:
            pass
        elif max_e >= stop_i and max_e != stop_i:
            has_containment = True
            break
        if stop_i > max_e:
            max_e = stop_i
        last_s = start_i
        last_e = stop_i
    if has_containment:
        for i in range(len(decoded)):
            same = (starts == starts[i]) & (stops == stops[i])
            contained = (starts >= starts[i]) & (stops <= stops[i]) & (~same)
            adjusted[i] = max(0, int(lengths[i]) - int(lengths[contained].sum()))

    n = len(decoded)
    features = np.empty((n, 7), dtype=object)
    for i, row in enumerate(decoded):
        ratio = float(row[4])
        bias = float(row[5])
        length = float(max(0, int(adjusted[i])))
        bits = float(row[3])
        expected = (length / ratio) if ratio != 0.0 else float("nan")
        adj = (bits / expected) if expected not in (0.0,) and expected == expected else float("nan")
        features[i, 0] = ratio
        features[i, 1] = bias
        features[i, 2] = length
        features[i, 3] = abs(1.0 - ratio)
        features[i, 4] = expected
        features[i, 5] = adj
        features[i, 6] = str(row[6])
    probs = model.predict_proba(Pool(features, cat_features=[6]))[:, 1]
    for i, prob in zip(keep, probs):
        row = tuple(rows[i])
        fields = decoder_fields(row)
        if fields is None:
            continue
        pfam, start, stop, bits, ratio, bias, status = fields
        out[i] = (pfam, start, stop, float(prob), bits, ratio, bias, status)
    return out


def family_star_match(
    gt_acc: str,
    pred_pfam: str,
    fam2clan: Dict[str, str],
    ipr_to_pf: Dict[str, Set[str]],
) -> bool:
    pred = core_pfam(pred_pfam)
    members = ipr_to_pf.get(gt_acc)
    if members is None and gt_acc.startswith("PF"):
        members = {core_pfam(gt_acc)}
    if members and pred in members:
        return True
    pred_clan = clan_of(pred, fam2clan)
    if pred_clan is None:
        return False
    if members:
        return any(clan_of(member, fam2clan) == pred_clan for member in members)
    gt_clan = clan_of(gt_acc, fam2clan)
    return gt_clan is not None and gt_clan == pred_clan


def midpoint(start: int, stop: int) -> int:
    return (start + stop) // 2


def single_overlap(gt: Domain, pred_start: int, pred_stop: int) -> bool:
    _acc, start, stop = gt
    mid_gt = midpoint(start, stop)
    mid_pred = midpoint(pred_start, pred_stop)
    return (pred_start <= mid_gt <= pred_stop) or (start <= mid_pred <= stop)


def double_overlap(gt: Domain, pred_start: int, pred_stop: int) -> bool:
    _acc, start, stop = gt
    mid_gt = midpoint(start, stop)
    mid_pred = midpoint(pred_start, pred_stop)
    return (pred_start <= mid_gt <= pred_stop) and (start <= mid_pred <= stop)


def best_scores(
    gt_list: Sequence[Domain],
    preds: Sequence[Pred],
    fam2clan: Dict[str, str],
    ipr_to_pf: Dict[str, Set[str]],
) -> Tuple[List[float], List[float]]:
    """Best family* single-overlap and double-overlap* score for each GT domain."""
    missing = float("-inf")
    best_single = [missing] * len(gt_list)
    best_dstar = [missing] * len(gt_list)
    parsed: List[Tuple[str, int, int, float]] = []
    for pred in preds or []:
        try:
            parsed.append((str(pred[0]), int(pred[1]), int(pred[2]), float(pred[3])))
        except (TypeError, ValueError, IndexError):
            continue

    single_hits: List[List[int]] = [[] for _ in parsed]
    double_hits: List[List[int]] = [[] for _ in parsed]
    for pidx, (_pfam, start, stop, _score) in enumerate(parsed):
        for gidx, gt in enumerate(gt_list):
            if single_overlap(gt, start, stop):
                single_hits[pidx].append(gidx)
                if double_overlap(gt, start, stop):
                    double_hits[pidx].append(gidx)

    for gidx, gt in enumerate(gt_list):
        for pidx, (pfam, _start, _stop, score) in enumerate(parsed):
            if not family_star_match(gt[0], pfam, fam2clan, ipr_to_pf):
                continue
            if gidx in single_hits[pidx] and score > best_single[gidx]:
                best_single[gidx] = score
            if gidx in double_hits[pidx] and score > best_dstar[gidx]:
                best_dstar[gidx] = score

    # Double*: a single-overlap call can cover a GT domain that has no direct
    # double-overlap call, if that domain is the best overlap among the GT
    # domains touched by the call and the call itself has no double overlap.
    for gidx, gt in enumerate(gt_list):
        if best_dstar[gidx] != missing:
            continue
        for pidx, (pfam, start, stop, score) in enumerate(parsed):
            if double_hits[pidx] or len(single_hits[pidx]) <= 1:
                continue
            if gidx not in single_hits[pidx]:
                continue
            if not family_star_match(gt[0], pfam, fam2clan, ipr_to_pf):
                continue
            best = None
            best_key = None
            for other in single_hits[pidx]:
                _acc, gt_start, gt_stop = gt_list[other]
                overlap = max(0, min(stop, gt_stop) - max(start, gt_start) + 1)
                key = (overlap, gt_stop - gt_start + 1, -gt_start)
                if best is None or key > best_key:
                    best = other
                    best_key = key
            if best == gidx and score > best_dstar[gidx]:
                best_dstar[gidx] = score
    return best_single, best_dstar


def quantile_thresholds(sample: List[float], n: int, min_s: float, max_s: float) -> List[float]:
    if not sample:
        return []
    n = max(1, int(n))
    ordered = sorted(sample)
    last = len(ordered) - 1
    thresholds = []
    for i in range(n):
        q = 0.0 if n == 1 else i / float(n - 1)
        thresholds.append(ordered[int(q * last)])
    thresholds[0] = min_s
    thresholds[-1] = max_s
    return thresholds


def reservoir_scores(scores: Iterable[float]) -> Tuple[List[float], int, float, float]:
    rng = random.Random(ROC_SEED)
    sample: List[float] = []
    count = 0
    min_s: Optional[float] = None
    max_s: Optional[float] = None
    for score in scores:
        count += 1
        if min_s is None or score < min_s:
            min_s = score
        if max_s is None or score > max_s:
            max_s = score
        if len(sample) < RESERVOIR_SIZE:
            sample.append(score)
            continue
        j = rng.randint(0, count - 1)
        if j < RESERVOIR_SIZE:
            sample[j] = score
    if min_s is None or max_s is None:
        return sample, count, 0.0, 0.0
    return sample, count, min_s, max_s


def resolve_sidecar(checkpoint: Path, explicit: Optional[str], names: Sequence[str]) -> Optional[str]:
    if explicit:
        return explicit
    directory = checkpoint if checkpoint.is_dir() else checkpoint.parent
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return str(candidate)
    return None


def load_label_map(path: str) -> dict:
    mapping = load_table(path) if Path(path).suffix.lower() in {".pkl", ".pickle", ".json"} else None
    if mapping is None:
        raise ValueError(f"Label map must be JSON or pickle: {path}")
    if not isinstance(mapping, dict) or "None" not in mapping:
        raise ValueError(f"{path} must be a label map containing 'None'.")
    return mapping


def load_transitions(path: str) -> Any:
    suffix = Path(path).suffix.lower()
    if suffix in {".pkl", ".pickle", ".json"}:
        return load_table(path)
    raise ValueError(f"Transitions must be JSON or pickle: {path}")


def resolve_weight_file(checkpoint: Path) -> Path:
    """Prefer model.safetensors. Fall back to pytorch_model.bin."""
    if checkpoint.is_file():
        return checkpoint
    for name in ("model.safetensors", "pytorch_model.bin"):
        candidate = checkpoint / name
        if candidate.is_file():
            return candidate
    raise SystemExit(
        f"No model.safetensors or pytorch_model.bin in {checkpoint}."
    )


def read_state_dict(path: Path) -> Dict[str, Any]:
    if path.suffix.lower() == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise SystemExit("Install safetensors to load model.safetensors.") from exc
        return load_file(str(path))
    import torch

    try:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    except TypeError:
        state = torch.load(str(path), map_location="cpu")
    if not isinstance(state, dict):
        raise SystemExit(f"Expected a state dict in {path}.")
    return state


def load_model(args: argparse.Namespace):
    checkpoint = Path(args.checkpoint)
    label_map = resolve_sidecar(
        checkpoint,
        args.label_map,
        (
            "label_mapping.json",
            "pfam_label_mapping.json",
            "pfam_label_mapping.pkl",
            "pfam_idx_label_mapping.pkl",
        ),
    )
    transitions = resolve_sidecar(
        checkpoint,
        args.transitions,
        ("transitions.json", "transitions.pkl"),
    )
    if not label_map or not transitions:
        missing = []
        if not label_map:
            missing.append("--label-map")
        if not transitions:
            missing.append("--transitions")
        raise SystemExit(
            "Missing " + " and ".join(missing) + ". Pass the file, or place it in the checkpoint directory."
        )

    # PSALM-2 builds the architecture from src/config.yaml, then loads the
    # published model.safetensors. pytorch_model.bin remains accepted.
    try:
        from psalm_model import PSALM as PSALM2
    except ImportError:
        PSALM2 = None
    if PSALM2 is not None and hasattr(PSALM2, "from_checkpoint"):
        import torch

        weights = resolve_weight_file(checkpoint)
        model = PSALM2()
        model.load_state_dict(read_state_dict(weights))
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.set_decoder_resources(label_map, transitions)
        model._roc_backend = "psalm2"
        return model

    from psalm.psalm_model import PSALM, load_label_mapping_file

    transition_obj = load_transitions(transitions)
    if not isinstance(transition_obj, dict):
        raise SystemExit("This checkpoint loader needs a JSON transitions file.")
    model = PSALM.for_inference(
        str(checkpoint),
        model_name=args.base_model,
        label_mapping=load_label_mapping_file(label_map),
        transitions=transition_obj,
        device=args.device,
    )
    model._roc_backend = "psalm-length"
    return model


def load_tree(path: str):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(path)
    return model


def scan_one(model, sequence: str, seq_id: str, beam_size: int) -> List[Pred]:
    if getattr(model, "_roc_backend", "") == "psalm2":
        domains, _n_prefilter = model.scan(
            sequence=sequence,
            beam_size=beam_size,
            verbose=False,
        )
        return list(domains or [])
    result = model.scan(
        sequence=sequence,
        beam_size=beam_size,
        verbose=False,
        _seq_id=seq_id,
        _print_output=False,
    )
    return list(result[seq_id] or [])


def scan_fasta(
    model,
    fasta: str,
    tree,
    beam_size: int,
    progress_every: int,
    label: str,
    stitch: bool,
) -> Dict[str, List[Pred]]:
    from Bio import SeqIO

    scored: Dict[str, List[Pred]] = {}
    n = 0
    for record in SeqIO.parse(fasta, "fasta"):
        seq_id = (record.id or "").strip() or f"seq{n + 1}"
        sequence = str(record.seq)
        domains = scan_one(model, sequence, seq_id, beam_size)
        if stitch:
            from psalm.inference.stitch import stitch_domains

            domains, _stats = stitch_domains(domains, sequence)
        scored[seq_id] = score_domain_rows(domains, tree)
        n += 1
        if progress_every and n % progress_every == 0:
            print(f"[{label}] {n:,} sequences", flush=True)
    print(f"[{label}] {n:,} sequences", flush=True)
    return scored


def iter_scores(preds_by_id: Dict[str, List[Pred]]) -> Iterable[float]:
    for preds in preds_by_id.values():
        for pred in preds:
            try:
                yield float(pred[3])
            except (TypeError, ValueError, IndexError):
                continue


def count_hits(best: Sequence[float], thresholds: Sequence[float]) -> List[int]:
    hits = [0] * len(thresholds)
    for score in best:
        if score == float("-inf"):
            continue
        j = bisect_right(thresholds, score) - 1
        for i in range(j + 1):
            hits[i] += 1
    return hits


def count_false_positives(preds_by_id: Dict[str, List[Pred]], thresholds: Sequence[float]) -> List[int]:
    counts = [0] * len(thresholds)
    for score in iter_scores(preds_by_id):
        j = bisect_right(thresholds, score) - 1
        for i in range(j + 1):
            counts[i] += 1
    return counts


def write_table(
    path: str,
    thresholds: Sequence[float],
    false_positives: Sequence[int],
    single_hits: Sequence[int],
    double_hits: Sequence[int],
    n_gt: int,
    denominator: float,
) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("threshold\tfalse_positives\tmean_fp_per_family\tsingle_sensitivity\tdouble_sensitivity\n")
        for thr, fp, so, do in zip(thresholds, false_positives, single_hits, double_hits):
            handle.write(
                f"{thr:.8g}\t{fp}\t{fp / denominator:.8g}\t"
                f"{(so / n_gt) if n_gt else 0.0:.8g}\t{(do / n_gt) if n_gt else 0.0:.8g}\n"
            )


def plot_curve(
    path_stem: str,
    thresholds: Sequence[float],
    false_positives: Sequence[int],
    single_hits: Sequence[int],
    double_hits: Sequence[int],
    n_gt: int,
    ylim: Tuple[float, float],
    denominator: float,
    image_format: str,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, LogFormatterMathtext, LogLocator, MultipleLocator, NullFormatter

    xs = []
    ys_single = []
    ys_double = []
    for fp, so, do in zip(false_positives, single_hits, double_hits):
        x = fp / denominator
        if x <= 0:
            continue
        xs.append(x)
        ys_single.append((so / n_gt) if n_gt else 0.0)
        ys_double.append((do / n_gt) if n_gt else 0.0)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.plot(xs, ys_single, color="#1f4e79", linestyle="-", linewidth=1.8, label="single overlap")
    ax.plot(xs, ys_double, color="#1f4e79", linestyle="--", linewidth=1.8, label="double overlap")
    ax.set_xlabel("Mean false positives per family")
    ax.set_ylabel("Fraction of true positives")
    ax.set_xscale("log", base=10)
    ax.set_xlim(left=1e-4)
    ax.set_ylim(ylim[0], ylim[1])
    if ylim == (0.0, 1.0):
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    else:
        ax.yaxis.set_major_locator(MultipleLocator(0.01))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.yaxis.set_minor_locator(MultipleLocator(0.005))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_locator(LogLocator(base=10.0))
    ax.xaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    ax.xaxis.set_minor_locator(LogLocator(base=10.0, subs=list(range(2, 10))))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", color="#d9d9d9", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path_stem + "." + image_format, dpi=200)
    print(f"wrote {path_stem + '.' + image_format}", flush=True)
    plt.close(fig)


def main() -> int:
    args = parse_args()
    domain_dict = load_domain_dict(args.domain_dict)
    fam2clan = load_clan_map(args.clan_map)
    ipr_to_pf = load_interpro_map(args.interpro_map)

    model = load_model(args)
    tree = load_tree(args.tree_score)

    subset = load_fam_subset(args.fam_subset, fam2clan, args.fam_subset_famstar)
    eval_preds = scan_fasta(
        model, args.fasta, tree, args.beam_size, args.progress_every, "eval", args.stitch
    )
    neg_preds = scan_fasta(
        model,
        args.negatives_fasta,
        tree,
        args.beam_size,
        args.progress_every,
        "negatives",
        args.stitch,
    )

    # Thresholds are chosen to match the paper.
    sample, n_scores, min_s, max_s = reservoir_scores(iter_scores(eval_preds))
    if n_scores == 0:
        raise SystemExit("No tree scores on the evaluation FASTA.")
    thresholds = quantile_thresholds(sample, ROC_N, min_s, max_s)
    print(f"[thresholds] n={len(thresholds)} scored_domains={n_scores:,}", flush=True)

    best_single: List[float] = []
    best_double: List[float] = []
    missing_gt = 0
    for seq_id, preds in eval_preds.items():
        gt_list = lookup_domains(domain_dict, seq_id)
        if gt_list is None:
            missing_gt += 1
            continue
        gt_list = filter_domains(gt_list, subset)
        if any(acc.startswith("IPR") for acc, _s, _e in gt_list) and not ipr_to_pf:
            raise SystemExit("Domain dictionary uses InterPro accessions; pass --interpro-map.")
        single, double = best_scores(gt_list, preds, fam2clan, ipr_to_pf)
        best_single.extend(single)
        best_double.extend(double)
    n_gt = len(best_single)
    if n_gt == 0:
        raise SystemExit("No ground-truth domains matched the evaluation FASTA IDs.")
    if missing_gt:
        print(f"[gt] sequences with no domain-dictionary entry: {missing_gt:,}", flush=True)

    single_hits = count_hits(best_single, thresholds)
    double_hits = count_hits(best_double, thresholds)
    false_positives = count_false_positives(neg_preds, thresholds)

    table_path = args.output + ".tsv"
    write_table(
        table_path,
        thresholds,
        false_positives,
        single_hits,
        double_hits,
        n_gt,
        args.fp_denominator,
    )
    print(f"wrote {table_path}", flush=True)
    plot_curve(
        args.output,
        thresholds,
        false_positives,
        single_hits,
        double_hits,
        n_gt,
        tuple(args.ylim),
        args.fp_denominator,
        args.format,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
