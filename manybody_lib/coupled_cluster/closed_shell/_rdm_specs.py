"""Generated original-basis spin-summed closed-shell CC density terms.

Regenerate with symbolic_derivations/closed_shell/generate_rccsd_rdm_contractions.py.
Each block lists its normal-ordered terms and its reference contributions.
"""


CCS_ONE_RDM = (
    (
        'oo',
        (
            (-1, 1, 'aj,ai->ij', ('l1', 't1')),
        ),
        (
            (2, 1, 'ij->ij', ('eye_o',)),
        ),
    ),
    (
        'ov',
        (
            (-1, 1, 'bc,ac,bi->ia', ('l1', 't1', 't1')),
            (2, 1, 'ai->ia', ('t1',)),
        ),
        (),
    ),
    (
        'vo',
        (
            (1, 1, 'ai->ai', ('l1',)),
        ),
        (),
    ),
    (
        'vv',
        (
            (1, 1, 'ac,bc->ab', ('l1', 't1')),
        ),
        (),
    ),
)


CCS_TWO_RDM = (
    (
        'oooo',
        (),
        (
            (4, 1, 'ik,jl->ijkl', ('eye_o', 'eye_o')),
            (-2, 1, 'ik,al,aj->ijkl', ('eye_o', 'l1', 't1')),
            (-2, 1, 'il,jk->ijkl', ('eye_o', 'eye_o')),
            (1, 1, 'il,ak,aj->ijkl', ('eye_o', 'l1', 't1')),
            (1, 1, 'jk,al,ai->ijkl', ('eye_o', 'l1', 't1')),
            (-2, 1, 'jl,ak,ai->ijkl', ('eye_o', 'l1', 't1')),
        ),
    ),
    (
        'oovo',
        (
            (-2, 1, 'bk,ai,bj->ijak', ('l1', 't1', 't1')),
            (1, 1, 'bk,aj,bi->ijak', ('l1', 't1', 't1')),
        ),
        (
            (1, 1, 'ik,bc,ac,bj->ijak', ('eye_o', 'l1', 't1', 't1')),
            (-2, 1, 'ik,aj->ijak', ('eye_o', 't1')),
            (-2, 1, 'jk,bc,ac,bi->ijak', ('eye_o', 'l1', 't1', 't1')),
            (4, 1, 'jk,ai->ijak', ('eye_o', 't1')),
        ),
    ),
    (
        'vooo',
        (),
        (
            (-1, 1, 'ij,ak->aijk', ('eye_o', 'l1')),
            (2, 1, 'ik,aj->aijk', ('eye_o', 'l1')),
        ),
    ),
    (
        'oovv',
        (
            (-2, 1, 'cd,ai,bd,cj->ijab', ('l1', 't1', 't1', 't1')),
            (1, 1, 'cd,aj,bd,ci->ijab', ('l1', 't1', 't1', 't1')),
            (1, 1, 'cd,ad,bi,cj->ijab', ('l1', 't1', 't1', 't1')),
            (-2, 1, 'cd,ad,bj,ci->ijab', ('l1', 't1', 't1', 't1')),
            (4, 1, 'ai,bj->ijab', ('t1', 't1')),
            (-2, 1, 'aj,bi->ijab', ('t1', 't1')),
        ),
        (),
    ),
    (
        'vovo',
        (
            (-1, 1, 'aj,bi->aibj', ('l1', 't1')),
        ),
        (
            (2, 1, 'ij,ac,bc->aibj', ('eye_o', 'l1', 't1')),
        ),
    ),
    (
        'ovvo',
        (
            (2, 1, 'aj,bi->iabj', ('l1', 't1')),
        ),
        (
            (-1, 1, 'ij,ac,bc->iabj', ('eye_o', 'l1', 't1')),
        ),
    ),
    (
        'vovv',
        (
            (-1, 1, 'ad,bi,cd->aibc', ('l1', 't1', 't1')),
            (2, 1, 'ad,bd,ci->aibc', ('l1', 't1', 't1')),
        ),
        (),
    ),
)


CCD_ONE_RDM = (
    (
        'oo',
        (
            (-1, 1, 'abjc,abic->ij', ('l2', 't2')),
        ),
        (
            (2, 1, 'ij->ij', ('eye_o',)),
        ),
    ),
    (
        'vv',
        (
            (1, 1, 'acde,bcde->ab', ('l2', 't2')),
        ),
        (),
    ),
)


CCD_TWO_RDM = (
    (
        'oooo',
        (
            (1, 1, 'abkl,abij->ijkl', ('l2', 't2')),
        ),
        (
            (4, 1, 'ik,jl->ijkl', ('eye_o', 'eye_o')),
            (-2, 1, 'ik,ablc,abjc->ijkl', ('eye_o', 'l2', 't2')),
            (-2, 1, 'il,jk->ijkl', ('eye_o', 'eye_o')),
            (1, 1, 'il,abkc,abjc->ijkl', ('eye_o', 'l2', 't2')),
            (1, 1, 'jk,ablc,abic->ijkl', ('eye_o', 'l2', 't2')),
            (-2, 1, 'jl,abkc,abic->ijkl', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'oovv',
        (
            (-2, 1, 'cdef,abie,cdjf->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abje,cdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abei,cdjf->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,abej,cdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abef,cdij->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acij,bdef->ijab', ('l2', 't2', 't2')),
            (4, 1, 'cdef,acie,bdjf->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acie,bdfj->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acji,bdef->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acje,bdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acje,bdfi->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acei,bdjf->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acei,bdfj->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acej,bdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acfj,bdei->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acfe,bdij->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acfe,bdji->ijab', ('l2', 't2', 't2')),
            (4, 1, 'abij->ijab', ('t2',)),
            (-2, 1, 'abji->ijab', ('t2',)),
        ),
        (),
    ),
    (
        'vvoo',
        (
            (1, 1, 'abij->abij', ('l2',)),
        ),
        (),
    ),
    (
        'vovo',
        (
            (-1, 1, 'acjd,bcid->aibj', ('l2', 't2')),
            (-1, 1, 'cajd,bcdi->aibj', ('l2', 't2')),
        ),
        (
            (2, 1, 'ij,acde,bcde->aibj', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'ovvo',
        (
            (2, 1, 'acjd,bcid->iabj', ('l2', 't2')),
            (-1, 1, 'acjd,bcdi->iabj', ('l2', 't2')),
        ),
        (
            (-1, 1, 'ij,acde,bcde->iabj', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'vvvv',
        (
            (1, 1, 'abef,cdef->abcd', ('l2', 't2')),
        ),
        (),
    ),
)


CCSD_ONE_RDM = (
    (
        'oo',
        (
            (-1, 1, 'aj,ai->ij', ('l1', 't1')),
            (-1, 1, 'abjc,abic->ij', ('l2', 't2')),
        ),
        (
            (2, 1, 'ij->ij', ('eye_o',)),
        ),
    ),
    (
        'ov',
        (
            (-1, 1, 'bc,ac,bi->ia', ('l1', 't1', 't1')),
            (2, 1, 'bc,abic->ia', ('l1', 't2')),
            (-1, 1, 'bc,abci->ia', ('l1', 't2')),
            (-1, 1, 'bcde,ad,bcie->ia', ('l2', 't1', 't2')),
            (-1, 1, 'bcde,bi,acde->ia', ('l2', 't1', 't2')),
            (2, 1, 'ai->ia', ('t1',)),
        ),
        (),
    ),
    (
        'vo',
        (
            (1, 1, 'ai->ai', ('l1',)),
        ),
        (),
    ),
    (
        'vv',
        (
            (1, 1, 'ac,bc->ab', ('l1', 't1')),
            (1, 1, 'acde,bcde->ab', ('l2', 't2')),
        ),
        (),
    ),
)


CCSD_TWO_RDM = (
    (
        'oooo',
        (
            (1, 1, 'abkl,ai,bj->ijkl', ('l2', 't1', 't1')),
            (1, 1, 'abkl,abij->ijkl', ('l2', 't2')),
        ),
        (
            (4, 1, 'ik,jl->ijkl', ('eye_o', 'eye_o')),
            (-2, 1, 'ik,al,aj->ijkl', ('eye_o', 'l1', 't1')),
            (-2, 1, 'ik,ablc,abjc->ijkl', ('eye_o', 'l2', 't2')),
            (-2, 1, 'il,jk->ijkl', ('eye_o', 'eye_o')),
            (1, 1, 'il,ak,aj->ijkl', ('eye_o', 'l1', 't1')),
            (1, 1, 'il,abkc,abjc->ijkl', ('eye_o', 'l2', 't2')),
            (1, 1, 'jk,al,ai->ijkl', ('eye_o', 'l1', 't1')),
            (1, 1, 'jk,ablc,abic->ijkl', ('eye_o', 'l2', 't2')),
            (-2, 1, 'jl,ak,ai->ijkl', ('eye_o', 'l1', 't1')),
            (-2, 1, 'jl,abkc,abic->ijkl', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'oovo',
        (
            (-2, 1, 'bk,ai,bj->ijak', ('l1', 't1', 't1')),
            (1, 1, 'bk,aj,bi->ijak', ('l1', 't1', 't1')),
            (-2, 1, 'bk,abij->ijak', ('l1', 't2')),
            (1, 1, 'bk,abji->ijak', ('l1', 't2')),
            (-2, 1, 'bckd,ai,bcjd->ijak', ('l2', 't1', 't2')),
            (1, 1, 'bckd,aj,bcid->ijak', ('l2', 't1', 't2')),
            (1, 1, 'bckd,ad,bj,ci->ijak', ('l2', 't1', 't1', 't1')),
            (1, 1, 'bckd,ad,bcji->ijak', ('l2', 't1', 't2')),
            (1, 1, 'bckd,bi,acjd->ijak', ('l2', 't1', 't2')),
            (-2, 1, 'bckd,bj,acid->ijak', ('l2', 't1', 't2')),
            (1, 1, 'bckd,bj,acdi->ijak', ('l2', 't1', 't2')),
            (1, 1, 'bckd,ci,abdj->ijak', ('l2', 't1', 't2')),
        ),
        (
            (1, 1, 'ik,bc,ac,bj->ijak', ('eye_o', 'l1', 't1', 't1')),
            (-2, 1, 'ik,bc,abjc->ijak', ('eye_o', 'l1', 't2')),
            (1, 1, 'ik,bc,abcj->ijak', ('eye_o', 'l1', 't2')),
            (1, 1, 'ik,bcde,ad,bcje->ijak', ('eye_o', 'l2', 't1', 't2')),
            (1, 1, 'ik,bcde,bj,acde->ijak', ('eye_o', 'l2', 't1', 't2')),
            (-2, 1, 'ik,aj->ijak', ('eye_o', 't1')),
            (-2, 1, 'jk,bc,ac,bi->ijak', ('eye_o', 'l1', 't1', 't1')),
            (4, 1, 'jk,bc,abic->ijak', ('eye_o', 'l1', 't2')),
            (-2, 1, 'jk,bc,abci->ijak', ('eye_o', 'l1', 't2')),
            (-2, 1, 'jk,bcde,ad,bcie->ijak', ('eye_o', 'l2', 't1', 't2')),
            (-2, 1, 'jk,bcde,bi,acde->ijak', ('eye_o', 'l2', 't1', 't2')),
            (4, 1, 'jk,ai->ijak', ('eye_o', 't1')),
        ),
    ),
    (
        'vooo',
        (
            (-1, 1, 'abjk,bi->aijk', ('l2', 't1')),
        ),
        (
            (-1, 1, 'ij,ak->aijk', ('eye_o', 'l1')),
            (2, 1, 'ik,aj->aijk', ('eye_o', 'l1')),
        ),
    ),
    (
        'oovv',
        (
            (-2, 1, 'cd,ai,bd,cj->ijab', ('l1', 't1', 't1', 't1')),
            (4, 1, 'cd,ai,bcjd->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,ai,bcdj->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,aj,bd,ci->ijab', ('l1', 't1', 't1', 't1')),
            (-2, 1, 'cd,aj,bcid->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,aj,bcdi->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,ad,bi,cj->ijab', ('l1', 't1', 't1', 't1')),
            (-2, 1, 'cd,ad,bj,ci->ijab', ('l1', 't1', 't1', 't1')),
            (1, 1, 'cd,ad,bcij->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,ad,bcji->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,bi,acjd->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,bi,acdj->ijab', ('l1', 't1', 't2')),
            (4, 1, 'cd,bj,acid->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,bj,acdi->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,bd,acij->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,bd,acji->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,ci,abjd->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,ci,abdj->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cd,cj,abid->ijab', ('l1', 't1', 't2')),
            (1, 1, 'cd,cj,abdi->ijab', ('l1', 't1', 't2')),
            (-2, 1, 'cdef,ai,be,cdjf->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,ai,cj,bdef->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,aj,be,cdif->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,aj,ci,bdef->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ae,bi,cdjf->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,ae,bj,cdif->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ae,bf,ci,dj->ijab', ('l2', 't1', 't1', 't1', 't1')),
            (1, 1, 'cdef,ae,bf,cdij->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,ae,ci,bdjf->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ae,ci,bdfj->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ae,cj,bdif->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ae,dj,bcfi->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,bi,cj,adef->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,bj,ci,adef->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,be,ci,adjf->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,be,cj,adif->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,be,cj,adfi->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,be,di,acfj->ijab', ('l2', 't1', 't1', 't2')),
            (1, 1, 'cdef,ci,dj,abef->ijab', ('l2', 't1', 't1', 't2')),
            (-2, 1, 'cdef,abie,cdjf->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abje,cdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abei,cdjf->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,abej,cdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,abef,cdij->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acij,bdef->ijab', ('l2', 't2', 't2')),
            (4, 1, 'cdef,acie,bdjf->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acie,bdfj->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acji,bdef->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acje,bdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acje,bdfi->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acei,bdjf->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acei,bdfj->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acej,bdif->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acfj,bdei->ijab', ('l2', 't2', 't2')),
            (1, 1, 'cdef,acfe,bdij->ijab', ('l2', 't2', 't2')),
            (-2, 1, 'cdef,acfe,bdji->ijab', ('l2', 't2', 't2')),
            (4, 1, 'ai,bj->ijab', ('t1', 't1')),
            (-2, 1, 'aj,bi->ijab', ('t1', 't1')),
            (4, 1, 'abij->ijab', ('t2',)),
            (-2, 1, 'abji->ijab', ('t2',)),
        ),
        (),
    ),
    (
        'vvoo',
        (
            (1, 1, 'abij->abij', ('l2',)),
        ),
        (),
    ),
    (
        'vovo',
        (
            (-1, 1, 'aj,bi->aibj', ('l1', 't1')),
            (-1, 1, 'acjd,bcid->aibj', ('l2', 't2')),
            (-1, 1, 'cajd,bd,ci->aibj', ('l2', 't1', 't1')),
            (-1, 1, 'cajd,bcdi->aibj', ('l2', 't2')),
        ),
        (
            (2, 1, 'ij,ac,bc->aibj', ('eye_o', 'l1', 't1')),
            (2, 1, 'ij,acde,bcde->aibj', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'ovvo',
        (
            (2, 1, 'aj,bi->iabj', ('l1', 't1')),
            (-1, 1, 'acjd,bd,ci->iabj', ('l2', 't1', 't1')),
            (2, 1, 'acjd,bcid->iabj', ('l2', 't2')),
            (-1, 1, 'acjd,bcdi->iabj', ('l2', 't2')),
        ),
        (
            (-1, 1, 'ij,ac,bc->iabj', ('eye_o', 'l1', 't1')),
            (-1, 1, 'ij,acde,bcde->iabj', ('eye_o', 'l2', 't2')),
        ),
    ),
    (
        'vovv',
        (
            (-1, 1, 'ad,bi,cd->aibc', ('l1', 't1', 't1')),
            (2, 1, 'ad,bd,ci->aibc', ('l1', 't1', 't1')),
            (-1, 1, 'ad,bcid->aibc', ('l1', 't2')),
            (2, 1, 'ad,bcdi->aibc', ('l1', 't2')),
            (-1, 1, 'adef,bi,cdef->aibc', ('l2', 't1', 't2')),
            (-1, 1, 'adef,be,cf,di->aibc', ('l2', 't1', 't1', 't1')),
            (2, 1, 'adef,be,cdif->aibc', ('l2', 't1', 't2')),
            (-1, 1, 'adef,be,cdfi->aibc', ('l2', 't1', 't2')),
            (2, 1, 'adef,ci,bdef->aibc', ('l2', 't1', 't2')),
            (-1, 1, 'adef,ce,bdif->aibc', ('l2', 't1', 't2')),
            (-1, 1, 'adef,cf,bdei->aibc', ('l2', 't1', 't2')),
            (-1, 1, 'adef,di,bcef->aibc', ('l2', 't1', 't2')),
        ),
        (),
    ),
    (
        'vvvo',
        (
            (1, 1, 'baid,cd->abci', ('l2', 't1')),
        ),
        (),
    ),
    (
        'vvvv',
        (
            (1, 1, 'abef,ce,df->abcd', ('l2', 't1', 't1')),
            (1, 1, 'abef,cdef->abcd', ('l2', 't2')),
        ),
        (),
    ),
)
