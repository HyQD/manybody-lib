"""Transpose derivatives of the lower-rank corrections and triples source."""

from opt_einsum import contract

from ._rhs_t_dressing import DressedIntegrals
from ._rhs_t_intermediates import scatter_triples, source_intermediates, virtual_slabs


def _triples_from_lower(out, v_oovv, dressed, l1, l2):
    """Add the transpose of the T3 couplings to the R1 and R2 residuals."""
    fov = dressed.fov
    ovvv = dressed.block("ovvv")
    oovo = dressed.block("oovo")
    # Align the singleton in the four terms to the first axis of each group.
    # The antisymmetrizers account for the other placements of both labels.
    for slab in virtual_slabs(l1.shape[0], out.shape[1:], out.dtype):
        base = contract("ai,jkbc->abcijk", l1[slab], v_oovv).astype(
            out.dtype, copy=False
        )
        base += contract("ia,bcjk->abcijk", fov[:, slab], l2)
        base -= contract("adjk,idbc->abcijk", l2[slab], ovvv)
        base += contract("jkal,bcil->abcijk", oovo[:, :, slab, :], l2)
        scatter_triples(out, base, slab, virtual_axis=0, occupied=True)


def add_source_left(
    residuals, integrals, *, include_vvvv, t1, t2, t3, l1, l2, l3, crossed
):
    """Add the derivatives of Λ1·ΔR1, Λ2·ΔR2/4 and Λ3·R3(T3=0)/36."""
    r1, r2, r3 = residuals
    dressed = DressedIntegrals(integrals, t1, include_vvvv=include_vvvv)
    v_oovv = integrals.block("oovv")
    _triples_from_lower(r3, v_oovv, dressed, l1, l2)

    # The Λ2 contraction absorbs both two-label permutations. The explicit
    # T1 dressings of the two-body blocks use the shared T3–integral pairs.
    particle_lines, hole_lines = crossed
    r1 -= 0.25 * contract("abij,aijm->bm", l2, hole_lines)
    r1 -= 0.25 * contract("abij,abei->ej", l2, particle_lines)
    fov_seed = 0.25 * contract("abij,abeijm->me", l2, t3).astype(r1.dtype, copy=False)

    # The triples source has nine signed placements. Its contribution to the
    # Lagrangian is 1/4 Λ3 · (T2 A - T2 B), with no rank-six temporary.
    particle, hole = source_intermediates(dressed, t2)
    particle_seed = 0.25 * contract("abcijk,adjk->bcdi", l3, t2)
    hole_seed = -0.25 * contract("abcijk,bcil->lajk", l3, t2)
    t2_seed = 0.25 * contract("abcijk,bcdi->adjk", l3, particle)
    t2_seed -= 0.25 * contract("abcijk,lajk->bcil", l3, hole)

    oovo = dressed.block("oovo")
    ovvv = dressed.block("ovvv")
    fov = dressed.fov

    oovo_seed = 0.5 * contract("bcdi,bclm->lmdi", particle_seed, t2)
    t2_seed += 0.5 * contract("bcdi,lmdi->bclm", particle_seed, oovo)
    antisym_particle = particle_seed - particle_seed.swapaxes(0, 1)
    ovvv_seed = contract("bcdi,ceil->lbed", antisym_particle, t2)
    t2_seed += contract("bcdi,lbed->ceil", antisym_particle, ovvv)

    fov_seed += contract("lajk,dajk->ld", hole_seed, t2)
    t2_seed += contract("lajk,ld->dajk", hole_seed, fov)
    ovvv_seed += 0.5 * contract("lajk,dejk->lade", hole_seed, t2)
    t2_seed += 0.5 * contract("lajk,lade->dejk", hole_seed, ovvv)
    antisym_hole = hole_seed - hole_seed.swapaxes(2, 3)
    oovo_seed += contract("lajk,adkm->mldj", antisym_hole, t2)
    t2_seed += contract("lajk,mldj->adkm", antisym_hole, oovo)

    # Convert the full dense Euclidean derivative into independent double
    # excitation coordinates using the unnormalized pair antisymmetrizers.
    t2_seed = t2_seed - t2_seed.swapaxes(0, 1)
    r2 += t2_seed
    r2 -= t2_seed.swapaxes(2, 3)
    dressed.add_t1_derivative(
        r1,
        {
            "fov": fov_seed,
            "oovo": oovo_seed,
            "ovvv": ovvv_seed,
            "vvvo": particle_seed,
            "ovoo": hole_seed,
        },
    )
