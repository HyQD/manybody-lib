"""Direct numerical omitted-space orbital metric and driving-force kernels.

Contractions generated from the closed-shell symbolic algebra are stored in
_p_space_specs. Runtime evaluation has no symbolic dependency, constructs no
omitted excitation tensors, and does not normalize the CI amplitudes.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np
from opt_einsum import contract_expression

from ._p_space_specs import FORCE_METHODS, FORCE_SPECS, METRIC_METHODS, METRIC_SPECS


@dataclass(frozen=True)
class PSpaceMetric:
    """Projected orbital tangent overlaps, with shape (nvir,nocc,nvir,nocc).

    For alpha=(a,i), beta=(b,j), U = <u_alpha|u_beta>,
    V = <v_alpha|v_beta>, and C = <u_alpha|v_beta>, where u and v
    are the omitted-space projections of E_ai Psi and E_ia Psi.
    The transpose in M and N exchanges the *pairs*, without conjugation.
    The arrays are unnormalized.
    """

    U: np.ndarray
    V: np.ndarray
    C: np.ndarray

    @property
    def M(self) -> np.ndarray:
        return self.U + self.V.transpose(2, 3, 0, 1)

    @property
    def N(self) -> np.ndarray:
        return self.C + self.C.transpose(2, 3, 0, 1)


@dataclass(frozen=True)
class PSpaceForce:
    """Directional omitted-space Hamiltonian overlaps, shape (nvir,nocc)."""

    plus: np.ndarray
    minus: np.ndarray

    @property
    def g(self) -> np.ndarray:
        """Return g = Fplus - conjugate(Fminus), without CI normalization."""
        return self.plus - self.minus.conj()


@dataclass(frozen=True)
class PSpaceResult:
    """Metric and force in the same CI and working-orbital basis."""

    metric: PSpaceMetric
    force: PSpaceForce

    @property
    def U(self) -> np.ndarray:
        return self.metric.U

    @property
    def V(self) -> np.ndarray:
        return self.metric.V

    @property
    def C(self) -> np.ndarray:
        return self.metric.C

    @property
    def M(self) -> np.ndarray:
        return self.metric.M

    @property
    def N(self) -> np.ndarray:
        return self.metric.N

    @property
    def force_plus(self) -> np.ndarray:
        return self.force.plus

    @property
    def force_minus(self) -> np.ndarray:
        return self.force.minus

    @property
    def g(self) -> np.ndarray:
        return self.force.g


_RANKS = {
    "cis": (1,),
    "cid": (2,),
    "cisd": (1, 2),
    "cidt": (2, 3),
    "cisdt": (1, 2, 3),
}

_TRIPLES_HOLE_PERMUTATIONS = tuple(
    (0, 1, 2) + tuple(3 + p for p in permutation)
    for permutation in permutations(range(3))
)


def _numeric_array(value, name):
    a = np.asarray(value)
    if a.dtype.kind not in "iufc":
        raise TypeError(f"{name} must be a real or complex numeric array")
    return a


def _physical_triples(c3):
    """Remove the zero-wavefunction Matthews component without complex promotion."""
    null = c3.copy()
    for axes in _TRIPLES_HOLE_PERMUTATIONS[1:]:
        np.add(null, c3.transpose(axes), out=null)
    null /= 6
    np.subtract(c3, null, out=null)
    return null


@lru_cache(maxsize=1024)
def _contraction(equation, shapes):
    """Cache only the shape-dependent contraction plan, never tensor data."""
    return contract_expression(equation, *shapes, optimize="optimal")


class _Workspace:
    """Validate the supplied amplitude manifold and reuse conjugates/blocks."""

    def __init__(self, method, c0, amplitudes):
        ranks = _RANKS[method]
        if len(amplitudes) != len(ranks):
            raise ValueError("incorrect number of retained CI amplitude arrays")
        c0 = _numeric_array(c0, "c0")
        if c0.ndim != 0:
            raise ValueError("c0 must be scalar")
        arrays = [
            _numeric_array(value, f"c{rank}")
            for rank, value in zip(ranks, amplitudes, strict=True)
        ]
        first, rank = arrays[0], ranks[0]
        if first.ndim != 2 * rank:
            raise ValueError(f"c{rank} must have rank {2 * rank}")
        nvir, nocc = first.shape[0], first.shape[rank]
        for rank, value in zip(ranks, arrays, strict=True):
            shape = (nvir,) * rank + (nocc,) * rank
            if value.shape != shape:
                raise ValueError(f"c{rank} must have shape {shape}")
        self.amp_dtype = np.dtype(np.result_type(
            np.float64, c0.dtype, *(value.dtype for value in arrays)
        ))
        self.force_dtype = self.amp_dtype
        c0 = np.asarray(c0, dtype=self.amp_dtype)[()]
        self.data = {
            "nocc": nocc, "nvir": nvir, "c0": c0, "c0_star": c0.conjugate(),
        }
        for rank, value in zip(ranks, arrays, strict=True):
            array = np.asarray(value, dtype=self.amp_dtype)
            # The physical contractions are exactly invariant under the
            # Matthews null component. Removing it first avoids numerical
            # cancellation if input includes a large unphysical component.
            # The declared simultaneous-column symmetry is assumed, as in
            # the other closed-shell CI computational kernels.
            if rank == 3:
                array = _physical_triples(array)
            self.data[f"c{rank}"] = array
        self.nocc = nocc
        self.nvir = nvir
        self.slices = None
        self._operands = {}

    def bind_integrals(self, f, u, occupied, virtual):
        f = _numeric_array(f, "f")
        u = _numeric_array(u, "u")
        if f.ndim != 2 or f.shape[0] != f.shape[1]:
            raise ValueError("f must be a square orbital Fock matrix")
        norb = f.shape[0]
        if u.shape != (norb,) * 4:
            raise ValueError(f"u must have shape {(norb,) * 4}")
        if not isinstance(occupied, slice) or not isinstance(virtual, slice):
            raise TypeError("occupied and virtual must be slices")
        occ = range(*occupied.indices(norb))
        vir = range(*virtual.indices(norb))
        if len(occ) != self.nocc or len(vir) != self.nvir:
            raise ValueError("occupied and virtual slices do not match amplitude dimensions")
        if set(occ).intersection(vir):
            raise ValueError("occupied and virtual selections must be disjoint")
        self.data.update(f=f, u=u)
        self.slices = {"o": occupied, "v": virtual}
        self.force_dtype = np.dtype(np.result_type(self.amp_dtype, f.dtype, u.dtype))

    def operand(self, source, spaces):
        key = (source, spaces)
        if key in self._operands:
            return self._operands[key]
        if source.startswith("eye_"):
            dim = self.nocc if source == "eye_o" else self.nvir
            value = np.eye(dim, dtype=self.amp_dtype)
        elif source in ("f", "u"):
            if self.slices is None:
                raise ValueError("orbital integral slices are required")
            value = self.data[source][tuple(self.slices[s] for s in spaces)]
        elif source.endswith("_star"):
            original = self.operand(source[:-5], spaces)
            value = original.conj() if np.iscomplexobj(original) else original
        else:
            value = self.data[source]
        self._operands[key] = value
        return value

    def evaluate(self, shape, dtype, blocks, specs):
        result = np.zeros(shape, dtype=dtype)
        if not result.size:
            return result
        for block in blocks:
            for (numerator, denominator), scalar_keys, operand_specs, equation in specs[block]:
                coefficient = numerator / denominator
                for source in scalar_keys:
                    coefficient *= self.data[source]
                if coefficient == 0:
                    continue
                operands = tuple(self.operand(*spec) for spec in operand_specs)
                if not operands:
                    contribution = 1
                elif len(operands) == 1:
                    contribution = np.einsum(equation, operands[0], optimize=False)
                else:
                    expression = _contraction(
                        equation, tuple(operand.shape for operand in operands)
                    )
                    contribution = expression(*operands)
                result += coefficient * contribution
        return result

    def metric(self, method):
        keys = METRIC_METHODS[method]
        shape = (self.nvir, self.nocc, self.nvir, self.nocc)
        values = [
            self.evaluate(shape, self.amp_dtype, keys[kind], METRIC_SPECS)
            for kind in ("U", "V", "C")
        ]
        return PSpaceMetric(*values)

    def force(self, method):
        keys = FORCE_METHODS[method]
        shape = (self.nvir, self.nocc)
        values = [
            self.evaluate(shape, self.force_dtype, keys[kind], FORCE_SPECS)
            for kind in ("plus", "minus")
        ]
        return PSpaceForce(*values)


def _compute_metric(method, c0, amplitudes):
    return _Workspace(method, c0, amplitudes).metric(method)


def _compute_force(method, f, u, c0, amplitudes, occupied, virtual):
    work = _Workspace(method, c0, amplitudes)
    work.bind_integrals(f, u, occupied, virtual)
    return work.force(method)


def _compute(method, f, u, c0, amplitudes, occupied, virtual):
    work = _Workspace(method, c0, amplitudes)
    work.bind_integrals(f, u, occupied, virtual)
    return PSpaceResult(work.metric(method), work.force(method))
