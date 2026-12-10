"""Generate the expanded closed-shell RCCSDT and RCCDT equations as LaTeX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
from time import perf_counter


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from generate_rccsd_right import _render_component
from manybody_lib.symbolic.closed_shell import (
    derive_rccsdt_left,
    derive_rccsdt_right,
    occupied,
    virtual,
)
from manybody_lib.symbolic.closed_shell.equations.rccsdt import (
    _project_rccsdt_left_commutator,
)


def _components(side, equations):
    a, b, c = map(virtual, "abc")
    i, j, k = map(occupied, "ijk")
    if side == "right":
        return (
            ("energy", r"E_{\mathrm{CC}}", equations.energy, ()),
            ("singles", r"R^a_i", equations.singles, (a, i)),
            ("doubles", r"R^{ab}_{ij}", equations.doubles, (a, b, i, j)),
            ("triples", r"R^{abc}_{ijk}", equations.triples, (a, b, c, i, j, k)),
        )
    return (
        ("lagrangian", r"\mathcal{L}", equations.lagrangian, ()),
        ("singles", r"\widetilde R^i_a", equations.singles, (i, a)),
        ("doubles", r"\widetilde R^{ij}_{ab}", equations.doubles, (i, j, a, b)),
        ("triples", r"\widetilde R^{ijk}_{abc}", equations.triples, (i, j, k, a, b, c)),
    )


def _check_left(method, equations):
    checks = []
    for rank, label in enumerate(("singles", "doubles", "triples"), start=1):
        residual = getattr(equations, label)
        if residual is None:
            continue
        start = perf_counter()
        independent = _project_rccsdt_left_commutator(rank, method)
        if independent != residual:
            raise AssertionError(f"{method} {label} multiplier residual differs")
        checks.append(
            {"sector": label, "wall_seconds": perf_counter() - start}
        )
    return checks


def _peak_rss_kib():
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Darwin reports bytes rather than KiB.
    return (peak + 1023) // 1024 if sys.platform == "darwin" else peak


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("ccsdt", "ccdt"), default="ccsdt")
    parser.add_argument("--section", choices=("right", "left", "all"), default="all")
    parser.add_argument("--output-dir", type=Path, help="write a .tex file per side")
    parser.add_argument("--profile-json", type=Path, help="write derivation measurements")
    parser.add_argument(
        "--verify-commutator",
        action="store_true",
        help="check the left equations with an independent operator projection",
    )
    args = parser.parse_args()
    if args.verify_commutator and args.section == "right":
        parser.error("--verify-commutator requires a left section")

    methods = {"right": derive_rccsdt_right, "left": derive_rccsdt_left}
    sides = tuple(methods) if args.section == "all" else (args.section,)
    profile = {
        "method": args.method,
        "sections": [],
        "measurement": (
            "Wall time excludes LaTeX rendering. Peak RSS is cumulative for this "
            "process. When both sides are selected, they run in order and the left "
            "derivation may reuse the right equations."
        ),
    }
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    for side in sides:
        start = perf_counter()
        equations = methods[side](args.method)
        seconds = perf_counter() - start
        peak_rss = _peak_rss_kib()
        components = [
            (name, label, expression, indices)
            for name, label, expression, indices in _components(side, equations)
            if expression is not None
        ]
        profile["sections"].append(
            {
                "side": side,
                "wall_seconds": seconds,
                "peak_rss_kib": peak_rss,
                "term_counts": {
                    name: expression.term_count
                    for name, _, expression, _ in components
                },
            }
        )

        header = f"% Expanded R{args.method.upper()} {side} equations"
        body = "\n\n".join(
            (
                header,
                *(
                    _render_component(label, expression, indices)
                    for _, label, expression, indices in components
                ),
            )
        )
        if args.output_dir is None:
            print(body + "\n")
        else:
            destination = args.output_dir / f"r{args.method}_{side}.tex"
            destination.write_text(body + "\n", encoding="utf-8")
            print(destination)
        if side == "left" and args.verify_commutator:
            profile["commutator_checks"] = _check_left(args.method, equations)
            print("Verified all retained left sectors.", file=sys.stderr)

    if args.profile_json is not None:
        args.profile_json.write_text(
            json.dumps(profile, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
