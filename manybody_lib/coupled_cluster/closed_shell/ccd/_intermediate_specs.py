"""Generated original-integral CCD intermediate and residual contractions.

Regenerate with symbolic_derivations/closed_shell/generate_rccsd_optimized_contractions.py --method ccd.
"""


RIGHT_INTERMEDIATES = (
    (
        'W_oooo', 'oooo', (
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_oooo',)),
        ),
    ),
    (
        'B_vvoo', 'vvoo', (
            (2, 1, 'abcd->abcd', ('t2',)),
            (-1, 1, 'abdc->abcd', ('t2',)),
        ),
    ),
    (
        'L_oovv', 'oovv', (
            (2, 1, 'abcd->abcd', ('u_oovv',)),
            (-1, 1, 'abdc->abcd', ('u_oovv',)),
        ),
    ),
    (
        'Wr_ovvo', 'ovvo', (
            (1, 2, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 2, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_ovvo',)),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mabc,bcia->mi', ('L_oovv', 't2')),
            (1, 1, 'mi->mi', ('f_oo',)),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (1, 1, 'ae->ae', ('f_vv',)),
        ),
    ),
    (
        'Wr_ovov', 'ovov', (
            (1, 2, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (-1, 1, 'mbje->mbje', ('u_ovov',)),
        ),
    ),
)


RIGHT_DOUBLES = (
    (1, 1, 'cdij,abcd->abij', ('W_oooo', 't2')),
    (1, 1, 'cdij,abcd->abij', ('t2', 'u_vvvv')),
    (1, 1, 'abij->abij', ('u_vvoo',)),
)


RIGHT_DOUBLES_PAIR = (
    (1, 1, 'acid,dbcj->abij', ('B_vvoo', 'Wr_ovvo')),
    (-1, 1, 'ci,abcj->abij', ('F_oo', 't2')),
    (1, 1, 'ac,bcji->abij', ('F_vv', 't2')),
    (1, 1, 'caid,bdjc->abij', ('Wr_ovov', 't2')),
    (1, 1, 'cajd,bdci->abij', ('Wr_ovov', 't2')),
)


LEFT_INTERMEDIATES = (
    (
        'L_oovv', 'oovv', (
            (2, 1, 'abcd->abcd', ('u_oovv',)),
            (-1, 1, 'abdc->abcd', ('u_oovv',)),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mabc,bcia->mi', ('L_oovv', 't2')),
            (1, 1, 'mi->mi', ('f_oo',)),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (1, 1, 'ae->ae', ('f_vv',)),
        ),
    ),
    (
        'G_oo', 'oo', (
            (1, 1, 'abic,abmc->mi', ('l2', 't2')),
        ),
    ),
    (
        'G_vv', 'vv', (
            (-1, 1, 'abcd,ebcd->ae', ('l2', 't2')),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_oooo',)),
        ),
    ),
    (
        'W_ovov', 'ovov', (
            (-1, 1, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (1, 1, 'mbje->mbje', ('u_ovov',)),
        ),
    ),
    (
        'W_ovvo', 'ovvo', (
            (1, 1, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 1, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_ovvo',)),
        ),
    ),
)


LEFT_DOUBLES = (
    (2, 1, 'ijab->abij', ('L_oovv',)),
    (1, 1, 'cdij,cdef,efab->abij', ('l2', 't2', 'u_oovv')),
    (1, 1, 'cdij,cdab->abij', ('l2', 'u_vvvv')),
)


LEFT_DOUBLES_PAIR = (
    (-1, 1, 'ic,bajc->abij', ('F_oo', 'l2')),
    (1, 1, 'ca,cbij->abij', ('F_vv', 'l2')),
    (-1, 1, 'ci,jcba->abij', ('G_oo', 'L_oovv')),
    (1, 1, 'ac,ijcb->abij', ('G_vv', 'L_oovv')),
    (1, 2, 'ijcd,abcd->abij', ('W_oooo', 'l2')),
    (-1, 1, 'icda,bcjd->abij', ('W_ovov', 'l2')),
    (-1, 1, 'icdb,cajd->abij', ('W_ovov', 'l2')),
    (2, 1, 'icad,bcjd->abij', ('W_ovvo', 'l2')),
    (-1, 1, 'icbd,acjd->abij', ('W_ovvo', 'l2')),
)
