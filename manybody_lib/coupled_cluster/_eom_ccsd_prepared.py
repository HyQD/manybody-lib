"""Shared evaluation of fixed and trial-dependent EOM-CCSD intermediates."""

from collections import Counter

import numpy as np

from ._eom_ccsd import _matrix, _normal_order, _vector
from .closed_shell._contractions import add_terms
from .closed_shell._particle_ladder import ParticleLadder
from .spin_orbital._common import amplitudes


def _evaluate(definitions, values, sizes, dtype, *, release=None, ladder=None):
    """Only setup has disposable fixed blocks. Never mutate a borrowed array."""
    for name, spaces, terms in definitions:
        out = np.zeros(tuple(sizes[c] for c in spaces), dtype=dtype)
        add_terms(out, terms, values.__getitem__, ladder=ladder)
        values[name] = out
        if release is not None:
            for _, _, _, inputs in terms:
                for key in inputs:
                    release[key] -= 1
                    if not release[key]:
                        del values[key]


def _inputs(definitions):
    return (x for _, _, terms in definitions for _, _, _, names in terms for x in names)


class PreparedAction:
    """An unshifted operator at fixed T, shared by both sides and all vectors.

    Each instance owns a snapshot of its fixed blocks. Prepare a new object
    after an operator or cluster update. No trial arrays persist between calls.
    """

    def __init__(self, operators, t1, t2, column, schedules, closed_shell):
        nvir, nocc = t1.shape
        self._sizes = {"v": nvir, "o": nocc}
        self._shape = t1.shape
        self._closed_shell = closed_shell
        self._dtype = np.result_type(t1, t2, *operators.values())
        fixed, self._right, self._left = schedules
        selectors = {"o": slice(nocc), "v": slice(nocc, None)}
        values = dict(t1=t1, t2=t2, **column)
        # Count repeated uses, including the values needed in future actions.
        # Release partial T1 rotations as soon as their final consumer runs.
        uses = Counter(_inputs(fixed))
        retained = set(_inputs(self._left)) | set(_inputs(self._right))
        uses.update(retained)
        for name in uses:
            source, _, block = name.partition("_")
            if source in operators:
                values[name] = operators[source][tuple(selectors[k] for k in block)]
        borrowed = set(values) - column.keys()
        _evaluate(fixed, values, self._sizes, self._dtype, release=uses)
        # Pack the bare particle ladder once, after the partial rotations
        # have been released. A real matrix can multiply complex trials in
        # two real panels, avoiding a complex copy of the entire ladder.
        self._ladder = None
        key = "u_vvvv" if closed_shell else "v_vvvv"
        if key in retained:
            bare = values.pop(key)
            self._ladder = ParticleLadder(bare, real_split=bare.dtype.kind == "f")
        self._fixed = {
            k: v.copy() if k in borrowed else v
            for k, v in values.items()
            if k in retained
        }

    @property
    def nbytes(self):
        """Bytes of retained numerical data, excluding Python and BLAS overhead."""
        ladder_bytes = self._ladder.nbytes if self._ladder is not None else 0
        return ladder_bytes + sum(x.nbytes for x in self._fixed.values())

    def _apply(self, side, vector, graph):
        trial = _vector(side, vector, self._shape)
        values = self._fixed.copy()
        values.update({f"{side}{i}": x for i, x in enumerate(trial)})
        dtype = np.result_type(self._dtype, *trial)
        _evaluate(graph, values, self._sizes, dtype, ladder=self._ladder)
        raw = values["s2"]
        if self._closed_shell:
            doubles = (raw + raw.transpose(1, 0, 3, 2)) * 0.5
        else:
            pair = raw - raw.swapaxes(0, 1)
            doubles = (pair - pair.swapaxes(2, 3)) * 0.25
        return values["s0"][()], values["s1"], doubles

    def sigma_r(self, r0, r1, r2):
        """Return the unshifted right scalar, singles and doubles."""
        return self._apply("r", (r0, r1, r2), self._right)

    def sigma_l(self, l0, l1, l2):
        """Return the weighted bilinear transpose action, without conjugation."""
        return self._apply("l", (l0, l1, l2), self._left)

    def sigma_r_batch(self, vectors):
        """Apply to an iterable of right triples, returning a tuple in input order."""
        return tuple(self.sigma_r(*v) for v in vectors)

    def sigma_l_batch(self, vectors):
        """Apply to an iterable of left triples, returning a tuple in input order."""
        return tuple(self.sigma_l(*v) for v in vectors)


def prepare_hamiltonian(h, interaction, t1, t2, schedules, *, closed_shell):
    """Compute the first column with the ordinary ground-state CCSD kernels."""
    if closed_shell:
        from .closed_shell import ccsd
    else:
        from .spin_orbital import ccsd
    t1, t2 = amplitudes(t1, t2)
    operators = _normal_order(h, interaction, t1.shape, closed_shell=closed_shell)
    f = operators["f"]
    interaction = operators["u" if closed_shell else "v"]
    energy = operators.pop("Eref") + ccsd.compute_correlation_energy(
        f, interaction, t1, t2
    )
    omega1, omega2 = ccsd.compute_rhs_t(f, interaction, t1, t2)
    column = {"E": np.asarray(energy), "O1": omega1, "O2": omega2}
    return PreparedAction(operators, t1, t2, column, schedules, closed_shell)


def prepare_one_body(b, t1, t2, schedules, *, closed_shell):
    """Prepare a single field operator with no two-electron integral array."""
    t1, t2 = amplitudes(t1, t2)
    operators = {"b": _matrix("b", b, sum(t1.shape))}
    return PreparedAction(operators, t1, t2, {}, schedules, closed_shell)
