"""Generated compact RCCSDT and RCCDT contractions in T1-dressed integrals.

Regenerate with symbolic_derivations/closed_shell/generate_rccsdt_optimized_contractions.py.
Rows contain numerator, denominator, einsum subscripts, operands, and a pair of
virtual labels whose exchange leaves the contraction unchanged, if there is one.
The four-virtual ladders are evaluated separately in _triples_ladder.py.
"""


# Blocks of the right equations in dependency order.
INTERMEDIATES = (
    (
        'B2', 'vvoo', (
            (2, 1, 'abij->abij', ('t2',), ''),
            (-1, 1, 'abji->abij', ('t2',), ''),
        ),
    ),
    (
        'B3', 'vvvooo', (
            (2, 1, 'abcijk->abcijk', ('t3',), ''),
            (-1, 1, 'abcjik->abcijk', ('t3',), ''),
            (-1, 1, 'abckji->abcijk', ('t3',), ''),
        ),
    ),
    (
        'L_ooov', 'ooov', (
            (2, 1, 'mnie->mnie', ('u_ooov',), ''),
            (-1, 1, 'nmie->mnie', ('u_ooov',), ''),
        ),
    ),
    (
        'L_oovv', 'oovv', (
            (2, 1, 'mnef->mnef', ('u_oovv',), ''),
            (-1, 1, 'mnfe->mnef', ('u_oovv',), ''),
        ),
    ),
    (
        'L_ovvv', 'ovvv', (
            (2, 1, 'maef->maef', ('u_ovvv',), ''),
            (-1, 1, 'mafe->maef', ('u_ovvv',), ''),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mi->mi', ('f_oo',), ''),
            (1, 1, 'mnef,efin->mi', ('L_oovv', 't2'), ''),
        ),
    ),
    (
        'F_vv', 'vv', (
            (1, 1, 'ae->ae', ('f_vv',), ''),
            (-1, 1, 'mnef,afmn->ae', ('L_oovv', 't2'), ''),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'mnij->mnij', ('u_oooo',), ''),
            (1, 1, 'mnef,efij->mnij', ('u_oovv', 't2'), ''),
        ),
    ),
    (
        'W_ovvo', 'ovvo', (
            (1, 1, 'mbej->mbej', ('u_ovvo',), ''),
            (1, 1, 'mnef,bfjn->mbej', ('L_oovv', 't2'), ''),
            (-1, 1, 'mnef,fbjn->mbej', ('u_oovv', 't2'), ''),
        ),
    ),
    (
        'W_ovov', 'ovov', (
            (1, 1, 'mbje->mbje', ('u_ovov',), ''),
            (-1, 1, 'mnfe,fbjn->mbje', ('u_oovv', 't2'), ''),
        ),
    ),
    (
        'Wr_ovvo', 'ovvo', (
            (1, 1, 'mbej->mbej', ('u_ovvo',), ''),
            (1, 2, 'mnef,bfjn->mbej', ('L_oovv', 't2'), ''),
            (-1, 2, 'mnef,fbjn->mbej', ('u_oovv', 't2'), ''),
        ),
    ),
    (
        'Wr_ovov', 'ovov', (
            (1, 1, 'mbje->mbje', ('u_ovov',), ''),
            (-1, 2, 'mnfe,fbjn->mbje', ('u_oovv', 't2'), ''),
        ),
    ),
    (
        'W_vvvo', 'vvvo', (
            (1, 1, 'abei->abei', ('u_vvvo',), ''),
            (-1, 1, 'me,abmi->abei', ('f_ov', 't2'), ''),
            (1, 1, 'nmie,abmn->abei', ('u_ooov', 't2'), ''),
            (-1, 1, 'mbef,faim->abei', ('u_ovvv', 't2'), ''),
            (-1, 1, 'mafe,fbim->abei', ('u_ovvv', 't2'), ''),
            (1, 1, 'mafe,fbmi->abei', ('L_ovvv', 't2'), ''),
            (-1, 1, 'mnef,fabnmi->abei', ('u_oovv', 'B3'), ''),
        ),
    ),
    (
        'W_ovoo', 'ovoo', (
            (1, 1, 'mbij->mbij', ('u_ovoo',), ''),
            (1, 1, 'mbef,efij->mbij', ('u_ovvv', 't2'), ''),
            (-1, 1, 'nmje,ebin->mbij', ('u_ooov', 't2'), ''),
            (-1, 1, 'mnie,ebjn->mbij', ('u_ooov', 't2'), ''),
            (1, 1, 'mnie,bejn->mbij', ('L_ooov', 't2'), ''),
            (1, 1, 'mnef,febnij->mbij', ('u_oovv', 'B3'), ''),
        ),
    ),
)


# Representatives before the column sums and the triples projection.
RIGHT = (
    (
        'R1', 'vo', (
            (1, 1, 'ai->ai', ('f_vo',), ''),
            (1, 1, 'me,aeim->ai', ('f_ov', 'B2'), ''),
            (1, 1, 'mafe,efim->ai', ('u_ovvv', 'B2'), ''),
            (-1, 1, 'mnie,aemn->ai', ('L_ooov', 't2'), ''),
            (1, 1, 'mnef,aefimn->ai', ('L_oovv', 't3'), 'ef'),
            (-1, 1, 'mnef,aefmin->ai', ('L_oovv', 't3'), ''),
        ),
    ),
    (
        'R2', 'vvoo', (
            (1, 2, 'abij->abij', ('u_vvoo',), ''),
            (1, 2, 'mnij,abmn->abij', ('u_oooo', 't2'), ''),
            (-1, 1, 'mi,abmj->abij', ('F_oo', 't2'), ''),
            (1, 1, 'ae,ebij->abij', ('F_vv', 't2'), ''),
            (1, 1, 'mbej,aeim->abij', ('Wr_ovvo', 'B2'), ''),
            (-1, 1, 'maie,bejm->abij', ('Wr_ovov', 't2'), ''),
            (-1, 1, 'maje,bemi->abij', ('Wr_ovov', 't2'), ''),
            (1, 2, 'me,eabmij->abij', ('f_ov', 'B3'), ''),
            (-1, 1, 'mnje,eabnim->abij', ('u_ooov', 'B3'), ''),
            (1, 1, 'mbef,eafmij->abij', ('u_ovvv', 'B3'), ''),
        ),
    ),
    (
        'R3', 'vvvooo', (
            (1, 1, 'abdj,dcik->abcijk', ('W_vvvo', 't2'), ''),
            (-1, 1, 'lbij,aclk->abcijk', ('W_ovoo', 't2'), ''),
            (1, 2, 'ad,dbcijk->abcijk', ('F_vv', 't3'), 'bc'),
            (-1, 2, 'lk,abcijl->abcijk', ('F_oo', 't3'), 'ab'),
            (1, 2, 'lmij,abclmk->abcijk', ('W_oooo', 't3'), 'ab'),
            (1, 2, 'lbdj,daclik->abcijk', ('W_ovvo', 'B3'), 'ac'),
            (-1, 2, 'lbjd,daclik->abcijk', ('W_ovov', 't3'), 'ac'),
            (-1, 1, 'lbid,adcljk->abcijk', ('W_ovov', 't3'), ''),
        ),
    ),
)


# Derivatives of lambda . R with respect to every operator block, linear
# in Lambda and independent of the integrals. The seeds are R*_bar.
DENSITIES = (
    (
        'W_ovoo_bar', 'ovoo', (
            (-1, 1, 'abcijk,aclk->lbij', ('R3_bar', 't2'), ''),
        ),
    ),
    (
        'W_vvvo_bar', 'vvvo', (
            (1, 1, 'abcijk,dcik->abdj', ('R3_bar', 't2'), ''),
        ),
    ),
    (
        'Wr_ovov_bar', 'ovov', (
            (-1, 1, 'abij,bejm->maie', ('R2_bar', 't2'), ''),
            (-1, 1, 'abij,bemi->maje', ('R2_bar', 't2'), ''),
        ),
    ),
    (
        'Wr_ovvo_bar', 'ovvo', (
            (1, 1, 'abij,aeim->mbej', ('R2_bar', 'B2'), ''),
        ),
    ),
    (
        'W_ovov_bar', 'ovov', (
            (-1, 2, 'abcijk,daclik->lbjd', ('R3_bar', 't3'), 'ac'),
            (-1, 1, 'abcijk,adcljk->lbid', ('R3_bar', 't3'), ''),
        ),
    ),
    (
        'W_ovvo_bar', 'ovvo', (
            (1, 2, 'abcijk,daclik->lbdj', ('R3_bar', 'B3'), 'ac'),
        ),
    ),
    (
        'W_oooo_bar', 'oooo', (
            (1, 2, 'abcijk,abclmk->lmij', ('R3_bar', 't3'), ''),
        ),
    ),
    (
        'F_vv_bar', 'vv', (
            (1, 1, 'abij,ebij->ae', ('R2_bar', 't2'), ''),
            (1, 2, 'abcijk,dbcijk->ad', ('R3_bar', 't3'), 'bc'),
        ),
    ),
    (
        'F_oo_bar', 'oo', (
            (-1, 1, 'abij,abmj->mi', ('R2_bar', 't2'), ''),
            (-1, 2, 'abcijk,abcijl->lk', ('R3_bar', 't3'), 'ab'),
        ),
    ),
    (
        'L_ovvv_bar', 'ovvv', (
            (1, 1, 'abei,fbmi->mafe', ('W_vvvo_bar', 't2'), ''),
        ),
    ),
    (
        'L_oovv_bar', 'oovv', (
            (1, 1, 'mi,efin->mnef', ('F_oo_bar', 't2'), ''),
            (-1, 1, 'ae,afmn->mnef', ('F_vv_bar', 't2'), ''),
            (1, 1, 'mbej,bfjn->mnef', ('W_ovvo_bar', 't2'), ''),
            (1, 2, 'mbej,bfjn->mnef', ('Wr_ovvo_bar', 't2'), ''),
            (1, 1, 'ai,aefimn->mnef', ('R1_bar', 't3'), ''),
            (-1, 1, 'ai,aefmin->mnef', ('R1_bar', 't3'), ''),
        ),
    ),
    (
        'L_ooov_bar', 'ooov', (
            (1, 1, 'mbij,bejn->mnie', ('W_ovoo_bar', 't2'), ''),
            (-1, 1, 'ai,aemn->mnie', ('R1_bar', 't2'), ''),
        ),
    ),
    (
        'u_ooov_bar', 'ooov', (
            (2, 1, 'mnie->mnie', ('L_ooov_bar',), ''),
            (-1, 1, 'mnie->nmie', ('L_ooov_bar',), ''),
            (1, 1, 'abei,abmn->nmie', ('W_vvvo_bar', 't2'), ''),
            (-1, 1, 'mbij,ebin->nmje', ('W_ovoo_bar', 't2'), ''),
            (-1, 1, 'mbij,ebjn->mnie', ('W_ovoo_bar', 't2'), ''),
            (-1, 1, 'abij,eabnim->mnje', ('R2_bar', 'B3'), ''),
        ),
    ),
    (
        'u_oovv_bar', 'oovv', (
            (2, 1, 'mnef->mnef', ('L_oovv_bar',), ''),
            (-1, 1, 'mnef->mnfe', ('L_oovv_bar',), ''),
            (1, 1, 'mnij,efij->mnef', ('W_oooo_bar', 't2'), ''),
            (-1, 1, 'mbej,fbjn->mnef', ('W_ovvo_bar', 't2'), ''),
            (-1, 1, 'mbje,fbjn->mnfe', ('W_ovov_bar', 't2'), ''),
            (-1, 2, 'mbej,fbjn->mnef', ('Wr_ovvo_bar', 't2'), ''),
            (-1, 2, 'mbje,fbjn->mnfe', ('Wr_ovov_bar', 't2'), ''),
            (-1, 1, 'abei,fabnmi->mnef', ('W_vvvo_bar', 'B3'), ''),
            (1, 1, 'mbij,febnij->mnef', ('W_ovoo_bar', 'B3'), ''),
        ),
    ),
    (
        'u_ovvv_bar', 'ovvv', (
            (2, 1, 'maef->maef', ('L_ovvv_bar',), ''),
            (-1, 1, 'maef->mafe', ('L_ovvv_bar',), ''),
            (-1, 1, 'abei,faim->mbef', ('W_vvvo_bar', 't2'), ''),
            (-1, 1, 'abei,fbim->mafe', ('W_vvvo_bar', 't2'), ''),
            (1, 1, 'mbij,efij->mbef', ('W_ovoo_bar', 't2'), ''),
            (1, 1, 'ai,efim->mafe', ('R1_bar', 'B2'), ''),
            (1, 1, 'abij,eafmij->mbef', ('R2_bar', 'B3'), ''),
        ),
    ),
    (
        'f_oo_bar', 'oo', (
            (1, 1, 'mi->mi', ('F_oo_bar',), ''),
        ),
    ),
    (
        'f_vv_bar', 'vv', (
            (1, 1, 'ae->ae', ('F_vv_bar',), ''),
        ),
    ),
    (
        'u_oooo_bar', 'oooo', (
            (1, 1, 'mnij->mnij', ('W_oooo_bar',), ''),
            (1, 2, 'abij,abmn->mnij', ('R2_bar', 't2'), ''),
        ),
    ),
    (
        'u_ovvo_bar', 'ovvo', (
            (1, 1, 'mbej->mbej', ('W_ovvo_bar',), ''),
            (1, 1, 'mbej->mbej', ('Wr_ovvo_bar',), ''),
        ),
    ),
    (
        'u_ovov_bar', 'ovov', (
            (1, 1, 'mbje->mbje', ('W_ovov_bar',), ''),
            (1, 1, 'mbje->mbje', ('Wr_ovov_bar',), ''),
        ),
    ),
    (
        'u_vvvo_bar', 'vvvo', (
            (1, 1, 'abei->abei', ('W_vvvo_bar',), ''),
        ),
    ),
    (
        'f_ov_bar', 'ov', (
            (-1, 1, 'abei,abmi->me', ('W_vvvo_bar', 't2'), ''),
            (1, 1, 'ai,aeim->me', ('R1_bar', 'B2'), ''),
            (1, 2, 'abij,eabmij->me', ('R2_bar', 'B3'), 'ab'),
        ),
    ),
    (
        'u_ovoo_bar', 'ovoo', (
            (1, 1, 'mbij->mbij', ('W_ovoo_bar',), ''),
        ),
    ),
    (
        'f_vo_bar', 'vo', (
            (1, 1, 'ai->ai', ('R1_bar',), ''),
        ),
    ),
    (
        'u_vvoo_bar', 'vvoo', (
            (1, 2, 'abij->abij', ('R2_bar',), ''),
        ),
    ),
)


# Derivatives of lambda . R with respect to the amplitudes.
LEFT = (
    (
        'B3_bar', 'vvvooo', (
            (-1, 1, 'abei,mnef->fabnmi', ('W_vvvo_bar', 'u_oovv'), ''),
            (1, 1, 'mbij,mnef->febnij', ('W_ovoo_bar', 'u_oovv'), ''),
            (1, 2, 'abij,me->eabmij', ('R2_bar', 'f_ov'), 'ab'),
            (-1, 1, 'abij,mnje->eabnim', ('R2_bar', 'u_ooov'), ''),
            (1, 1, 'abij,mbef->eafmij', ('R2_bar', 'u_ovvv'), ''),
            (1, 2, 'abcijk,lbdj->daclik', ('R3_bar', 'W_ovvo'), 'ac'),
        ),
    ),
    (
        'B2_bar', 'vvoo', (
            (1, 1, 'ai,me->aeim', ('R1_bar', 'f_ov'), ''),
            (1, 1, 'ai,mafe->efim', ('R1_bar', 'u_ovvv'), ''),
            (1, 1, 'abij,mbej->aeim', ('R2_bar', 'Wr_ovvo'), ''),
        ),
    ),
    (
        't2_bar', 'vvoo', (
            (2, 1, 'abij->abij', ('B2_bar',), ''),
            (-1, 1, 'abij->abji', ('B2_bar',), ''),
            (1, 1, 'mi,mnef->efin', ('F_oo_bar', 'L_oovv'), ''),
            (-1, 1, 'ae,mnef->afmn', ('F_vv_bar', 'L_oovv'), ''),
            (1, 1, 'mnij,mnef->efij', ('W_oooo_bar', 'u_oovv'), ''),
            (1, 1, 'mbej,mnef->bfjn', ('W_ovvo_bar', 'L_oovv'), ''),
            (-1, 1, 'mbej,mnef->fbjn', ('W_ovvo_bar', 'u_oovv'), ''),
            (-1, 1, 'mbje,mnfe->fbjn', ('W_ovov_bar', 'u_oovv'), ''),
            (1, 2, 'mbej,mnef->bfjn', ('Wr_ovvo_bar', 'L_oovv'), ''),
            (-1, 2, 'mbej,mnef->fbjn', ('Wr_ovvo_bar', 'u_oovv'), ''),
            (-1, 2, 'mbje,mnfe->fbjn', ('Wr_ovov_bar', 'u_oovv'), ''),
            (-1, 1, 'abei,me->abmi', ('W_vvvo_bar', 'f_ov'), ''),
            (1, 1, 'abei,nmie->abmn', ('W_vvvo_bar', 'u_ooov'), ''),
            (-1, 1, 'abei,mbef->faim', ('W_vvvo_bar', 'u_ovvv'), ''),
            (-1, 1, 'abei,mafe->fbim', ('W_vvvo_bar', 'u_ovvv'), ''),
            (1, 1, 'abei,mafe->fbmi', ('W_vvvo_bar', 'L_ovvv'), ''),
            (1, 1, 'mbij,mbef->efij', ('W_ovoo_bar', 'u_ovvv'), ''),
            (-1, 1, 'mbij,nmje->ebin', ('W_ovoo_bar', 'u_ooov'), ''),
            (-1, 1, 'mbij,mnie->ebjn', ('W_ovoo_bar', 'u_ooov'), ''),
            (1, 1, 'mbij,mnie->bejn', ('W_ovoo_bar', 'L_ooov'), ''),
            (-1, 1, 'ai,mnie->aemn', ('R1_bar', 'L_ooov'), ''),
            (1, 2, 'abij,mnij->abmn', ('R2_bar', 'u_oooo'), ''),
            (-1, 1, 'abij,mi->abmj', ('R2_bar', 'F_oo'), ''),
            (1, 1, 'abij,ae->ebij', ('R2_bar', 'F_vv'), ''),
            (-1, 1, 'abij,maie->bejm', ('R2_bar', 'Wr_ovov'), ''),
            (-1, 1, 'abij,maje->bemi', ('R2_bar', 'Wr_ovov'), ''),
            (1, 1, 'abcijk,abdj->dcik', ('R3_bar', 'W_vvvo'), ''),
            (-1, 1, 'abcijk,lbij->aclk', ('R3_bar', 'W_ovoo'), ''),
        ),
    ),
    (
        't3_bar', 'vvvooo', (
            (2, 1, 'abcijk->abcijk', ('B3_bar',), ''),
            (-1, 1, 'abcijk->abcjik', ('B3_bar',), ''),
            (-1, 1, 'abcijk->abckji', ('B3_bar',), ''),
            (1, 1, 'ai,mnef->aefimn', ('R1_bar', 'L_oovv'), 'ef'),
            (-1, 1, 'ai,mnef->aefmin', ('R1_bar', 'L_oovv'), ''),
            (1, 2, 'abcijk,ad->dbcijk', ('R3_bar', 'F_vv'), 'bc'),
            (-1, 2, 'abcijk,lk->abcijl', ('R3_bar', 'F_oo'), 'ab'),
            (1, 2, 'abcijk,lmij->abclmk', ('R3_bar', 'W_oooo'), 'ab'),
            (-1, 2, 'abcijk,lbjd->daclik', ('R3_bar', 'W_ovov'), 'ac'),
            (-1, 1, 'abcijk,lbid->adcljk', ('R3_bar', 'W_ovov'), ''),
        ),
    ),
)


# Derivative of the T1-dressed operators contracted with their densities.
SINGLES = (
    (
        't1_bar', 'vo', (
            (1, 1, 'im,ie->em', ('f_oo_bar', 'f_ov'), ''),
            (2, 1, 'ij,imje->em', ('f_oo_bar', 'u_ooov'), ''),
            (-1, 1, 'ij,mije->em', ('f_oo_bar', 'u_ooov'), ''),
            (2, 1, 'ia,imae->em', ('f_ov_bar', 'u_oovv'), ''),
            (-1, 1, 'ia,imea->em', ('f_ov_bar', 'u_oovv'), ''),
            (-1, 1, 'ei,mi->em', ('f_vo_bar', 'f_oo'), ''),
            (1, 1, 'am,ae->em', ('f_vo_bar', 'f_vv'), ''),
            (2, 1, 'ai,maei->em', ('f_vo_bar', 'u_ovvo'), ''),
            (-1, 1, 'ai,maie->em', ('f_vo_bar', 'u_ovov'), ''),
            (-1, 1, 'eb,mb->em', ('f_vv_bar', 'f_ov'), ''),
            (2, 1, 'ab,maeb->em', ('f_vv_bar', 'u_ovvv'), ''),
            (-1, 1, 'ab,mabe->em', ('f_vv_bar', 'u_ovvv'), ''),
            (1, 1, 'ijml,jile->em', ('u_oooo_bar', 'u_ooov'), ''),
            (1, 1, 'ijkm,ijke->em', ('u_oooo_bar', 'u_ooov'), ''),
            (1, 1, 'ijma,ijea->em', ('u_ooov_bar', 'u_oovv'), ''),
            (-1, 1, 'iejk,imjk->em', ('u_ovoo_bar', 'u_oooo'), ''),
            (1, 1, 'iamk,iaek->em', ('u_ovoo_bar', 'u_ovvo'), ''),
            (1, 1, 'iajm,iaje->em', ('u_ovoo_bar', 'u_ovov'), ''),
            (-1, 1, 'iejb,imjb->em', ('u_ovov_bar', 'u_ooov'), ''),
            (1, 1, 'iamb,iaeb->em', ('u_ovov_bar', 'u_ovvv'), ''),
            (-1, 1, 'iebj,mijb->em', ('u_ovvo_bar', 'u_ooov'), ''),
            (1, 1, 'iabm,iabe->em', ('u_ovvo_bar', 'u_ovvv'), ''),
            (-1, 1, 'iebc,imbc->em', ('u_ovvv_bar', 'u_oovv'), ''),
            (-1, 1, 'ebci,mbci->em', ('u_vvvo_bar', 'u_ovvo'), ''),
            (-1, 1, 'aeci,maic->em', ('u_vvvo_bar', 'u_ovov'), ''),
            (1, 1, 'abcm,abce->em', ('u_vvvo_bar', 'bare_vvvv'), ''),
            (-1, 1, 'abcm,ak,kbce->em', ('u_vvvo_bar', 't1', 'bare_ovvv'), ''),
            (-1, 1, 'abcm,bk,kaec->em', ('u_vvvo_bar', 't1', 'bare_ovvv'), ''),
            (1, 1, 'abcm,ak,bl,klce->em', ('u_vvvo_bar', 't1', 't1', 'bare_oovv'), ''),
            (-1, 1, 'ebij,mbij->em', ('u_vvoo_bar', 'u_ovoo'), ''),
            (-1, 1, 'aeij,maji->em', ('u_vvoo_bar', 'u_ovoo'), ''),
            (1, 1, 'abmj,abej->em', ('u_vvoo_bar', 'u_vvvo'), ''),
            (1, 1, 'abim,baei->em', ('u_vvoo_bar', 'u_vvvo'), ''),
        ),
    ),
)


# Operator derivative of the energy beyond its T1-dressed reference part.
ENERGY_DENSITIES = (
    (
        'L_oovv_bar', 'oovv', (
            (1, 1, 'abij->ijab', ('t2',), ''),
        ),
    ),
)


# Amplitude derivatives of the energy, the left residual at zero Lambda.
ENERGY_SOURCE = (
    (
        't1_bar', 'vo', (
            (2, 1, 'me->em', ('f_ov',), ''),
        ),
    ),
    (
        't2_bar', 'vvoo', (
            (1, 1, 'ijab->abij', ('L_oovv',), ''),
        ),
    ),
)
