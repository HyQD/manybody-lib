"""Refresh the equation sections of the standalone EOM-CCSD documents."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DERIVATIONS = ROOT / "symbolic_derivations"


def _actions(derive, render):
    for operator in ("H", "B"):
        right, left = render(operator, derive(operator))
        yield operator + "-right", right
        yield operator + "-left", left


def spin_orbital():
    from symbolic_derivations.SymPy.spin_orbital_eom_ccsd import (
        derive_actions,
        render_action_sides,
    )
    from symbolic_derivations.SymPy.spin_orbital_eom_ccsd_rdms import (
        derive_eom_rdms,
        render_block,
    )

    yield from _actions(derive_actions, render_action_sides)
    rdms = derive_eom_rdms()
    for kind in ("one", "two"):
        yield kind, "\n\n".join(render_block(k, v) for k, v in rdms[kind].items())


def closed_shell():
    from symbolic_derivations.closed_shell.generate_eom_ccsd import (
        derive_eom_ccsd,
        render_action_sides,
    )
    from symbolic_derivations.closed_shell.generate_eom_ccsd_rdms import (
        derive_eom_ccsd_rdms,
        render_block,
    )

    yield from _actions(derive_eom_ccsd, render_action_sides)
    rdms = derive_eom_ccsd_rdms()
    for kind, blocks in (("one", rdms.one_body), ("two", rdms.two_body)):
        yield kind, "\n\n".join(map(render_block, blocks))


def closed_shell_t1transformed():
    from symbolic_derivations.closed_shell.eom_ccsd_t1transformed import sections

    yield from sections()


def factorized():
    from dev.eom_ccsd_factorized_latex import sections

    yield from sections()


DOCUMENTS = {
    "factorized": ("closed_shell/eom_ccsd_factorized", factorized),
    "spin-orbital": ("SymPy/spin_orbital_eom_ccsd", spin_orbital),
    "closed-shell": ("closed_shell/closed_shell_eom_ccsd", closed_shell),
    "closed-shell-t1": (
        "closed_shell/closed_shell_eom_ccsd_t1transformed",
        closed_shell_t1transformed,
    ),
}


def _refresh(source, sections):
    for key, body in sections:
        begin, end = f"% BEGIN GENERATED {key}\n", f"% END GENERATED {key}\n"
        if source.count(begin) != 1 or source.count(end) != 1:
            raise ValueError(f"Expected a single pair of markers for {key}")
        start = source.index(begin) + len(begin)
        stop = source.index(end, start)
        source = source[:start] + body + "\n" + source[stop:]
    return source


def _compile(path):
    with tempfile.TemporaryDirectory() as output:
        subprocess.run(
            [
                "latexmk",
                "-pdf",
                "-silent",
                "-interaction=nonstopmode",
                "-halt-on-error",
                f"-outdir={output}",
                path.name,
            ],
            cwd=path.parent,
            check=True,
        )
        pdf = path.with_suffix(".pdf")
        shutil.copyfile(Path(output) / pdf.name, pdf)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true", help="check without writing")
    options.add_argument("--pdf", action="store_true", help="also compile with latexmk")
    parser.add_argument(
        "--document", choices=DOCUMENTS, help="select one document (default: all)"
    )
    args = parser.parse_args()
    stale = []
    selected = [args.document] if args.document else DOCUMENTS
    for key in selected:
        name, generate = DOCUMENTS[key]
        path = DERIVATIONS / f"{name}_expressions.tex"
        previous = path.read_text(encoding="utf-8")
        current = _refresh(previous, generate())
        if previous != current:
            if args.check:
                stale.append(path.name)
                continue
            path.write_text(current, encoding="utf-8")
        if args.pdf:
            _compile(path)
        print(f"Verified {path.name}", flush=True)
    if stale:
        raise SystemExit("Stale equation sections in " + ", ".join(stale))


if __name__ == "__main__":
    main()
