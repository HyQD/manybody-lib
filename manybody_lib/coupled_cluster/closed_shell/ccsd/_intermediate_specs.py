"""Generated original-integral CCSD intermediate and residual contractions.

Regenerate with symbolic_derivations/closed_shell/generate_rccsd_optimized_contractions.py.
"""


RIGHT_INTERMEDIATES = (
    (
        'B_vvoo', 'vvoo', (
            (2, 1, 'abcd->abcd', ('t2',)),
            (-1, 1, 'abdc->abcd', ('t2',)),
        ),
    ),
    (
        'F_ov', 'ov', (
            (1, 1, 'me->me', ('f_ov',)),
            (2, 1, 'ab,mbea->me', ('t1', 'u_oovv')),
            (-1, 1, 'ab,mbae->me', ('t1', 'u_oovv')),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'ai,bj,mnab->mnij', ('t1', 't1', 'u_oovv')),
            (1, 1, 'ai,mnaj->mnij', ('t1', 'u_oovo')),
            (1, 1, 'aj,mnia->mnij', ('t1', 'u_ooov')),
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_oooo',)),
        ),
    ),
    (
        'tau_vvoo', 'vvoo', (
            (1, 1, 'ai,bj->abij', ('t1', 't1')),
            (1, 1, 'abij->abij', ('t2',)),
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
            (-1, 1, 'ba,cj,maec->mbej', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'ba,maej->mbej', ('t1', 'u_oovo')),
            (1, 1, 'aj,mbea->mbej', ('t1', 'u_ovvv')),
            (-1, 2, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_ovvo',)),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mabc,bcia->mi', ('L_oovv', 't2')),
            (1, 1, 'mi->mi', ('f_oo',)),
            (1, 1, 'ma,ai->mi', ('f_ov', 't1')),
            (-1, 1, 'ab,ci,mbac->mi', ('t1', 't1', 'u_oovv')),
            (2, 1, 'ab,ci,mbca->mi', ('t1', 't1', 'u_oovv')),
            (2, 1, 'ab,mbia->mi', ('t1', 'u_ooov')),
            (-1, 1, 'ab,mbai->mi', ('t1', 'u_oovo')),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (-1, 1, 'be,ab->ae', ('f_ov', 't1')),
            (1, 1, 'ae->ae', ('f_vv',)),
            (1, 1, 'ab,cd,dbec->ae', ('t1', 't1', 'u_oovv')),
            (-2, 1, 'ab,cd,dbce->ae', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'bc,caeb->ae', ('t1', 'u_ovvv')),
            (2, 1, 'bc,cabe->ae', ('t1', 'u_ovvv')),
        ),
    ),
    (
        'Wr_ovov', 'ovov', (
            (1, 1, 'ba,cj,mace->mbje', ('t1', 't1', 'u_oovv')),
            (1, 1, 'ba,maje->mbje', ('t1', 'u_ooov')),
            (-1, 1, 'aj,mbae->mbje', ('t1', 'u_ovvv')),
            (1, 2, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (-1, 1, 'mbje->mbje', ('u_ovov',)),
        ),
    ),
)


RIGHT_SINGLES = (
    (1, 1, 'abic,cb->ai', ('B_vvoo', 'F_ov')),
    (-1, 1, 'bcid,ae,decb->ai', ('B_vvoo', 't1', 'u_oovv')),
    (1, 1, 'bcid,dacb->ai', ('B_vvoo', 'u_ovvv')),
    (-1, 1, 'bi,ab->ai', ('f_oo', 't1')),
    (-1, 1, 'bc,ab,ci->ai', ('f_ov', 't1', 't1')),
    (1, 1, 'ai->ai', ('f_vo',)),
    (1, 1, 'ab,bi->ai', ('f_vv', 't1')),
    (-2, 1, 'ab,cd,ei,dbce->ai', ('t1', 't1', 't1', 'u_oovv')),
    (1, 1, 'ab,cd,ei,dbec->ai', ('t1', 't1', 't1', 'u_oovv')),
    (1, 1, 'ab,cd,dbic->ai', ('t1', 't1', 'u_ooov')),
    (-2, 1, 'ab,cd,dbci->ai', ('t1', 't1', 'u_oovo')),
    (-2, 1, 'bi,acde,debc->ai', ('t1', 't2', 'u_oovv')),
    (1, 1, 'bi,acde,decb->ai', ('t1', 't2', 'u_oovv')),
    (2, 1, 'bc,di,cabd->ai', ('t1', 't1', 'u_ovvv')),
    (-1, 1, 'bc,di,cadb->ai', ('t1', 't1', 'u_ovvv')),
    (-1, 1, 'bc,caib->ai', ('t1', 'u_ovov')),
    (2, 1, 'bc,cabi->ai', ('t1', 'u_ovvo')),
    (-2, 1, 'abcd,cdib->ai', ('t2', 'u_ooov')),
    (1, 1, 'abcd,cdbi->ai', ('t2', 'u_oovo')),
)


RIGHT_DOUBLES = (
    (1, 1, 'cdij,abcd->abij', ('W_oooo', 't2')),
    (1, 1, 'ac,bd,ei,fj,cdef->abij', ('t1', 't1', 't1', 't1', 'u_oovv')),
    (1, 1, 'ac,bd,efij,cdef->abij', ('t1', 't1', 't2', 'u_oovv')),
    (1, 1, 'ac,bd,cdij->abij', ('t1', 't1', 'u_oooo')),
    (1, 1, 'cdij,abcd->abij', ('tau_vvoo', 'u_vvvv')),
    (1, 1, 'abij->abij', ('u_vvoo',)),
)


RIGHT_DOUBLES_PAIR = (
    (1, 1, 'acid,dbcj->abij', ('B_vvoo', 'Wr_ovvo')),
    (-1, 1, 'ci,abcj->abij', ('F_oo', 't2')),
    (1, 1, 'ac,bcji->abij', ('F_vv', 't2')),
    (1, 1, 'caid,bdjc->abij', ('Wr_ovov', 't2')),
    (1, 1, 'cajd,bdci->abij', ('Wr_ovov', 't2')),
    (1, 1, 'ac,bd,ei,cdej->abij', ('t1', 't1', 't1', 'u_oovo')),
    (-1, 1, 'ac,di,ej,cbde->abij', ('t1', 't1', 't1', 'u_ovvv')),
    (-1, 1, 'ac,di,cbdj->abij', ('t1', 't1', 'u_ovvo')),
    (-1, 1, 'ac,dj,cbid->abij', ('t1', 't1', 'u_ovov')),
    (-1, 1, 'ac,deij,cbde->abij', ('t1', 't2', 'u_ovvv')),
    (-1, 1, 'ac,cbij->abij', ('t1', 'u_ovoo')),
    (1, 1, 'ci,abcj->abij', ('t1', 'u_vvvo')),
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
            (1, 1, 'ma,ai->mi', ('f_ov', 't1')),
            (-1, 1, 'ab,ci,mbac->mi', ('t1', 't1', 'u_oovv')),
            (2, 1, 'ab,ci,mbca->mi', ('t1', 't1', 'u_oovv')),
            (2, 1, 'ab,mbia->mi', ('t1', 'u_ooov')),
            (-1, 1, 'ab,mbai->mi', ('t1', 'u_oovo')),
        ),
    ),
    (
        'F_ov', 'ov', (
            (1, 1, 'me->me', ('f_ov',)),
            (2, 1, 'ab,mbea->me', ('t1', 'u_oovv')),
            (-1, 1, 'ab,mbae->me', ('t1', 'u_oovv')),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (-1, 1, 'be,ab->ae', ('f_ov', 't1')),
            (1, 1, 'ae->ae', ('f_vv',)),
            (1, 1, 'ab,cd,dbec->ae', ('t1', 't1', 'u_oovv')),
            (-2, 1, 'ab,cd,dbce->ae', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'bc,caeb->ae', ('t1', 'u_ovvv')),
            (2, 1, 'bc,cabe->ae', ('t1', 'u_ovvv')),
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
        'W_ovoo', 'ovoo', (
            (1, 1, 'ma,baji->mbij', ('F_ov', 't2')),
            (-1, 1, 'ba,ci,dj,macd->mbij', ('t1', 't1', 't1', 'u_oovv')),
            (-1, 1, 'ba,ci,macj->mbij', ('t1', 't1', 'u_oovo')),
            (-1, 1, 'ba,cj,maic->mbij', ('t1', 't1', 'u_ooov')),
            (-1, 1, 'ba,cdij,macd->mbij', ('t1', 't2', 'u_oovv')),
            (-1, 1, 'ba,maij->mbij', ('t1', 'u_oooo')),
            (1, 1, 'ai,cj,mbac->mbij', ('t1', 't1', 'u_ovvv')),
            (2, 1, 'ai,bcjd,mdac->mbij', ('t1', 't2', 'u_oovv')),
            (-1, 1, 'ai,bcjd,mdca->mbij', ('t1', 't2', 'u_oovv')),
            (-1, 1, 'ai,bcdj,mdac->mbij', ('t1', 't2', 'u_oovv')),
            (1, 1, 'ai,mbaj->mbij', ('t1', 'u_ovvo')),
            (-1, 1, 'aj,bcdi,mdca->mbij', ('t1', 't2', 'u_oovv')),
            (1, 1, 'aj,mbia->mbij', ('t1', 'u_ovov')),
            (2, 1, 'bajc,mcia->mbij', ('t2', 'u_ooov')),
            (-1, 1, 'bajc,mcai->mbij', ('t2', 'u_oovo')),
            (-1, 1, 'baci,mcaj->mbij', ('t2', 'u_oovo')),
            (-1, 1, 'bacj,mcia->mbij', ('t2', 'u_ooov')),
            (1, 1, 'acij,mbac->mbij', ('t2', 'u_ovvv')),
            (1, 1, 'mbij->mbij', ('u_ovoo',)),
        ),
    ),
    (
        'W_ovov', 'ovov', (
            (-1, 1, 'ba,cj,mace->mbje', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'ba,maje->mbje', ('t1', 'u_ooov')),
            (1, 1, 'aj,mbae->mbje', ('t1', 'u_ovvv')),
            (-1, 1, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (1, 1, 'mbje->mbje', ('u_ovov',)),
        ),
    ),
    (
        'W_ovvo', 'ovvo', (
            (1, 1, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 1, 'ba,cj,maec->mbej', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'ba,maej->mbej', ('t1', 'u_oovo')),
            (1, 1, 'aj,mbea->mbej', ('t1', 'u_ovvv')),
            (-1, 1, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_ovvo',)),
        ),
    ),
    (
        'left_ladder_vvoo', 'vvoo', (
            (1, 1, 'cdij,cdab->abij', ('l2', 'u_vvvv')),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'ai,bj,mnab->mnij', ('t1', 't1', 'u_oovv')),
            (1, 1, 'ai,mnaj->mnij', ('t1', 'u_oovo')),
            (1, 1, 'aj,mnia->mnij', ('t1', 'u_ooov')),
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_oooo',)),
        ),
    ),
)


LEFT_SINGLES = (
    (-1, 1, 'ib,ab->ai', ('F_oo', 'l1')),
    (2, 1, 'ia->ai', ('F_ov',)),
    (-1, 1, 'ba,cdie,cdbe->ai', ('F_ov', 'l2', 't2')),
    (1, 1, 'ba,bi->ai', ('F_vv', 'l1')),
    (-2, 1, 'bc,dc,ibad->ai', ('G_oo', 't1', 'u_oovv')),
    (1, 1, 'bc,dc,ibda->ai', ('G_oo', 't1', 'u_oovv')),
    (1, 1, 'bc,ibca->ai', ('G_oo', 'u_ooov')),
    (-2, 1, 'bc,ibac->ai', ('G_oo', 'u_oovo')),
    (2, 1, 'bc,bd,idac->ai', ('G_vv', 't1', 'u_oovv')),
    (-1, 1, 'bc,bd,idca->ai', ('G_vv', 't1', 'u_oovv')),
    (-2, 1, 'bc,ibac->ai', ('G_vv', 'u_ovvv')),
    (1, 1, 'bc,ibca->ai', ('G_vv', 'u_ovvv')),
    (-1, 1, 'ibcd,abcd->ai', ('W_ovoo', 'l2')),
    (-1, 1, 'ibca,bc->ai', ('W_ovov', 'l1')),
    (2, 1, 'ibac,bc->ai', ('W_ovvo', 'l1')),
    (1, 1, 'bcid,be,cf,gd,efag->ai', ('l2', 't1', 't1', 't1', 'u_oovv')),
    (1, 1, 'bcid,be,cf,efad->ai', ('l2', 't1', 't1', 'u_oovo')),
    (-1, 1, 'bcid,be,fd,ecaf->ai', ('l2', 't1', 't1', 'u_ovvv')),
    (-2, 1, 'bcid,be,cfdg,egaf->ai', ('l2', 't1', 't2', 'u_oovv')),
    (1, 1, 'bcid,be,cfdg,egfa->ai', ('l2', 't1', 't2', 'u_oovv')),
    (1, 1, 'bcid,be,cfgd,egaf->ai', ('l2', 't1', 't2', 'u_oovv')),
    (-1, 1, 'bcid,be,ecad->ai', ('l2', 't1', 'u_ovvo')),
    (-1, 1, 'bcid,ce,fd,ebfa->ai', ('l2', 't1', 't1', 'u_ovvv')),
    (1, 1, 'bcid,ce,bfgd,egfa->ai', ('l2', 't1', 't2', 'u_oovv')),
    (-1, 1, 'bcid,ce,ebda->ai', ('l2', 't1', 'u_ovov')),
    (1, 1, 'bcid,ed,bcfg,fgae->ai', ('l2', 't1', 't2', 'u_oovv')),
    (1, 1, 'bcid,bcef,efad->ai', ('l2', 't2', 'u_oovo')),
    (-1, 1, 'bcid,befd,fcae->ai', ('l2', 't2', 'u_ovvv')),
    (-1, 1, 'bcid,cedf,fbae->ai', ('l2', 't2', 'u_ovvv')),
    (2, 1, 'bcid,cedf,fbea->ai', ('l2', 't2', 'u_ovvv')),
    (-1, 1, 'bcid,cefd,fbea->ai', ('l2', 't2', 'u_ovvv')),
    (1, 1, 'bcid,bcad->ai', ('l2', 'u_vvvo')),
    (1, 1, 'abic,bc->ai', ('left_ladder_vvoo', 't1')),
)


LEFT_DOUBLES = (
    (2, 1, 'ijab->abij', ('L_oovv',)),
    (1, 1, 'cdij,ce,df,efab->abij', ('l2', 't1', 't1', 'u_oovv')),
    (1, 1, 'cdij,cdef,efab->abij', ('l2', 't2', 'u_oovv')),
    (1, 1, 'abij->abij', ('left_ladder_vvoo',)),
)


LEFT_DOUBLES_PAIR = (
    (-1, 1, 'ic,bajc->abij', ('F_oo', 'l2')),
    (2, 1, 'ia,bj->abij', ('F_ov', 'l1')),
    (-1, 1, 'ib,aj->abij', ('F_ov', 'l1')),
    (1, 1, 'ca,cbij->abij', ('F_vv', 'l2')),
    (-1, 1, 'ci,jcba->abij', ('G_oo', 'L_oovv')),
    (1, 1, 'ac,ijcb->abij', ('G_vv', 'L_oovv')),
    (1, 2, 'ijcd,abcd->abij', ('W_oooo', 'l2')),
    (-1, 1, 'icda,bcjd->abij', ('W_ovov', 'l2')),
    (-1, 1, 'icdb,cajd->abij', ('W_ovov', 'l2')),
    (2, 1, 'icad,bcjd->abij', ('W_ovvo', 'l2')),
    (-1, 1, 'icbd,acjd->abij', ('W_ovvo', 'l2')),
    (1, 1, 'ci,cd,jdab->abij', ('l1', 't1', 'u_oovv')),
    (-2, 1, 'ci,cd,jdba->abij', ('l1', 't1', 'u_oovv')),
    (-1, 1, 'ci,jcab->abij', ('l1', 'u_ovvv')),
    (2, 1, 'ci,jcba->abij', ('l1', 'u_ovvv')),
    (1, 1, 'ac,dc,ijbd->abij', ('l1', 't1', 'u_oovv')),
    (-2, 1, 'ac,dc,ijdb->abij', ('l1', 't1', 'u_oovv')),
    (-2, 1, 'ac,ijcb->abij', ('l1', 'u_ooov')),
    (1, 1, 'ac,ijbc->abij', ('l1', 'u_oovo')),
    (-1, 1, 'cdij,ce,edab->abij', ('l2', 't1', 'u_ovvv')),
)
