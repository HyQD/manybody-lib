"""The T1-dressed blocks entering the factored spin-orbital CCSDT source."""

import numpy as np
from opt_einsum import contract

# Each block starts from its bare block, when present, and adds binary
# contractions. A pair of axes specifies an unnormalized antisymmetrizer.
# Creation indices transform with I-T1 and annihilation indices with I+T1.
_DRESSING = {
    "fov": ("f_ov", ((1, "mnef,fn->me", "v_oovv", "t1", None),)),
    "oovo": ("v_oovo", ((1, "mnef,fj->mnej", "v_oovv", "t1", None),)),
    "ovvv": ("v_ovvv", ((-1, "mnef,an->maef", "v_oovv", "t1", None),)),
    "ovvo_right": (
        "v_ovvo",
        ((1, "maef,fj->maej", "v_ovvv", "t1", None),),
    ),
    "ovvo_left": (
        "v_ovvo",
        ((-1, "mnej,an->maej", "v_oovo", "t1", None),),
    ),
    "oovo_one_creation": (
        None,
        ((1, "mnej,am->anej", "oovo", "t1", None),),
    ),
    "ovvv_one_annihilation": (
        None,
        ((1, "maef,ei->maif", "ovvv", "t1", None),),
    ),
    "vvvo": (
        "v_vvvo",
        (
            (-1, "mbej,am->abej", "ovvo_right", "t1", (0, 1)),
            (1, "anej,bn->abej", "oovo_one_creation", "t1", None),
        ),
    ),
    "ovoo": (
        "v_ovoo",
        (
            (-1, "mnij,an->maij", "v_oooo", "t1", None),
            (1, "maej,ei->maij", "ovvo_left", "t1", (2, 3)),
            (1, "maif,fj->maij", "ovvv_one_annihilation", "t1", None),
        ),
    ),
}

_BARE_VIRTUAL_DRESSING = (1, "abef,fj->abej", "v_vvvv", "t1", None)


class DressedIntegrals:
    """Evaluate selected normal-ordered blocks of the T1 similarity transform."""

    def __init__(self, integrals, t1, *, include_vvvv):
        self.integrals = integrals
        self.t1 = t1
        self.include_vvvv = include_vvvv
        self.dtype = np.result_type(t1.dtype, integrals.dtype)
        self._values = {}

    @property
    def fov(self):
        return self._value("fov")

    def block(self, signature):
        return self._value(signature)

    def _specification(self, name):
        bare, terms = _DRESSING[name]
        if name == "vvvo" and self.include_vvvv:
            terms = (*terms, _BARE_VIRTUAL_DRESSING)
        return bare, terms

    def _value(self, name):
        if name == "t1":
            return self.t1
        if name.startswith("v_"):
            return self.integrals.block(name[2:])
        if name == "f_ov":
            return self.integrals.f[self.integrals.o, self.integrals.v]
        if name not in self._values:
            bare, terms = self._specification(name)
            out = self._value(bare).astype(self.dtype, copy=True) if bare else None
            for coefficient, equation, first, second, axes in terms:
                value = coefficient * contract(
                    equation, self._value(first), self._value(second)
                )
                if axes:
                    value = value - value.swapaxes(*axes)
                if out is None:
                    out = value
                else:
                    out += value
            self._values[name] = out
        return self._values[name]

    def add_t1_derivative(self, out, seeds):
        """Accumulate the algebraic transpose action of the dressing Jacobian."""
        # Evaluating the inputs puts dependencies in forward topological order.
        for name in seeds:
            self._value(name)
        gradients = dict(seeds)
        for name in reversed(self._values):
            seed = gradients.pop(name, None)
            if seed is None:
                continue
            _, terms = self._specification(name)
            for coefficient, equation, first, second, axes in terms:
                (first_labels, second_labels), result_labels = _labels(equation)
                local_seed = seed if not axes else seed - seed.swapaxes(*axes)
                out += coefficient * contract(
                    f"{result_labels},{first_labels}->{second_labels}",
                    local_seed,
                    self._value(first),
                )
                if first in self._values:
                    contribution = coefficient * contract(
                        f"{result_labels},{second_labels}->{first_labels}",
                        local_seed,
                        self._value(second),
                    )
                    if first in gradients:
                        gradients[first] = gradients[first] + contribution
                    else:
                        gradients[first] = contribution


def _labels(equation):
    operands, output = equation.split("->")
    return operands.split(","), output
