"""Prepared EOM-CCSD schedules. See dev/generate_eom_ccsd_factorization.py.

Each block lists its name, orbital spaces and exact einsum terms.
Both sides end in a normalized doubles projection in the evaluator.
"""

H_FIXED = (
    ('d_ov', 'ov', (
        (1, 1, 'me->me', ('f_ov',)),
        (1, 1, 'fn,mnef->me', ('t1', 'v_oovv')),
    )),
    ('d_vv', 'vv', (
        (1, 1, 'ae->ae', ('f_vv',)),
        (1, 1, 'fn,anef->ae', ('t1', 'v_vovv')),
        (-1, 1, 'am,me->ae', ('t1', 'd_ov')),
    )),
    ('d_oo', 'oo', (
        (1, 1, 'mi->mi', ('f_oo',)),
        (1, 1, 'fn,mnif->mi', ('t1', 'v_ooov')),
        (1, 1, 'ei,me->mi', ('t1', 'd_ov')),
    )),
    ('F_vv', 'vv', (
        (1, 1, 'ae->ae', ('d_vv',)),
        (-1, 2, 'afmn,mnef->ae', ('t2', 'v_oovv')),
    )),
    ('F_oo', 'oo', (
        (1, 1, 'mi->mi', ('d_oo',)),
        (1, 2, 'efin,mnef->mi', ('t2', 'v_oovv')),
    )),
    ('F_ov', 'ov', (
        (1, 1, 'me->me', ('d_ov',)),
    )),
    ('D3_oooo', 'oooo', (
        (1, 1, 'pqrs->pqrs', ('v_oooo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_ooov')),
    )),
    ('D3_oovo', 'oovo', (
        (1, 1, 'pqrs->pqrs', ('v_oovo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_oovv')),
    )),
    ('D2_oooo', 'oooo', (
        (1, 1, 'pqrs->pqrs', ('D3_oooo',)),
        (1, 1, 'xr,pqxs->pqrs', ('t1', 'D3_oovo')),
    )),
    ('W_oooo', 'oooo', (
        (1, 1, 'mnij->mnij', ('D2_oooo',)),
        (1, 2, 'efij,mnef->mnij', ('t2', 'v_oovv')),
    )),
    ('D3_ovvo', 'ovvo', (
        (1, 1, 'pqrs->pqrs', ('v_ovvo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_ovvv')),
    )),
    ('D1_ovvo', 'ovvo', (
        (1, 1, 'pqrs->pqrs', ('D3_ovvo',)),
        (-1, 1, 'qx,pxrs->pqrs', ('t1', 'D3_oovo')),
    )),
    ('W_ovvo', 'ovvo', (
        (1, 1, 'mbej->mbej', ('D1_ovvo',)),
        (-1, 1, 'fbjn,mnef->mbej', ('t2', 'v_oovv')),
    )),
    ('D3_vvvo', 'vvvo', (
        (1, 1, 'pqrs->pqrs', ('v_vvvo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_vvvv')),
    )),
    ('D3_vovo', 'vovo', (
        (1, 1, 'pqrs->pqrs', ('v_vovo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_vovv')),
    )),
    ('D1_vvvo', 'vvvo', (
        (1, 1, 'pqrs->pqrs', ('D3_vvvo',)),
        (-1, 1, 'qx,pxrs->pqrs', ('t1', 'D3_vovo')),
    )),
    ('D0_vvvo', 'vvvo', (
        (1, 1, 'pqrs->pqrs', ('D1_vvvo',)),
        (-1, 1, 'px,xqrs->pqrs', ('t1', 'D1_ovvo')),
    )),
    ('D1_ovvv', 'ovvv', (
        (1, 1, 'pqrs->pqrs', ('v_ovvv',)),
        (-1, 1, 'qx,pxrs->pqrs', ('t1', 'v_oovv')),
    )),
    ('W_vvvo', 'vvvo', (
        (1, 1, 'abei->abei', ('D0_vvvo',)),
        (-1, 1, 'me,abmi->abei', ('F_ov', 't2')),
        (1, 2, 'abmn,mnei->abei', ('t2', 'D3_oovo')),
        (-1, 1, 'afmi,mbef->abei', ('t2', 'D1_ovvv')),
        (1, 1, 'bfmi,maef->abei', ('t2', 'D1_ovvv')),
    )),
    ('D3_ovoo', 'ovoo', (
        (1, 1, 'pqrs->pqrs', ('v_ovoo',)),
        (1, 1, 'xs,pqrx->pqrs', ('t1', 'v_ovov')),
    )),
    ('D2_ovoo', 'ovoo', (
        (1, 1, 'pqrs->pqrs', ('D3_ovoo',)),
        (1, 1, 'xr,pqxs->pqrs', ('t1', 'D3_ovvo')),
    )),
    ('D1_ovoo', 'ovoo', (
        (1, 1, 'pqrs->pqrs', ('D2_ovoo',)),
        (-1, 1, 'qx,pxrs->pqrs', ('t1', 'D2_oooo')),
    )),
    ('D2_ooov', 'ooov', (
        (1, 1, 'pqrs->pqrs', ('v_ooov',)),
        (1, 1, 'xr,pqxs->pqrs', ('t1', 'v_oovv')),
    )),
    ('W_ovoo', 'ovoo', (
        (1, 1, 'mbij->mbij', ('D1_ovoo',)),
        (-1, 1, 'me,beij->mbij', ('F_ov', 't2')),
        (1, 2, 'efij,mbef->mbij', ('t2', 'D1_ovvv')),
        (1, 1, 'bejn,mnie->mbij', ('t2', 'D2_ooov')),
        (-1, 1, 'bein,mnje->mbij', ('t2', 'D2_ooov')),
    )),
    ('D0_vovv', 'vovv', (
        (1, 1, 'pqrs->pqrs', ('v_vovv',)),
        (-1, 1, 'px,xqrs->pqrs', ('t1', 'v_oovv')),
    )),
)

H_L = (
    ('G_vv', 'vv', (
        (-1, 2, 'abij,ebij->ae', ('l2', 't2')),
    )),
    ('G_oo', 'oo', (
        (1, 2, 'abmj,abij->mi', ('t2', 'l2')),
    )),
    ('X', 'vooo', (
        (1, 1, 'efij,fm->emij', ('l2', 't1')),
    )),
    ('Y', 'oooo', (
        (1, 1, 'enij,em->mnij', ('X', 't1')),
        (1, 2, 'efij,efmn->mnij', ('l2', 't2')),
    )),
    ('s0', '', (
        (1, 1, ',->', ('l0', 'E')),
        (1, 1, 'ai,ai->', ('l1', 'O1')),
        (1, 4, 'abij,abij->', ('l2', 'O2')),
    )),
    ('s1', 'vo', (
        (1, 1, 'ia,->ai', ('F_ov', 'l0')),
        (1, 1, 'ei,ea->ai', ('l1', 'F_vv')),
        (-1, 1, 'im,am->ai', ('F_oo', 'l1')),
        (1, 1, 'ieam,em->ai', ('W_ovvo', 'l1')),
        (1, 2, 'efim,efam->ai', ('l2', 'W_vvvo')),
        (-1, 2, 'iemn,aemn->ai', ('W_ovoo', 'l2')),
        (-1, 1, 'eifa,ef->ai', ('D0_vovv', 'G_vv')),
        (-1, 1, 'mina,mn->ai', ('D2_ooov', 'G_oo')),
        (1, 1, 'ai,->ai', ('l1', 'E')),
        (1, 1, 'abij,bj->ai', ('l2', 'O1')),
    )),
    ('s2', 'vvoo', (
        (1, 1, 'ijab,->abij', ('v_oovv', 'l0')),
        (2, 1, 'aeij,eb->abij', ('l2', 'F_vv')),
        (-2, 1, 'abim,jm->abij', ('l2', 'F_oo')),
        (1, 2, 'abmn,ijmn->abij', ('l2', 'W_oooo')),
        (2, 1, 'ei,ejab->abij', ('l1', 'D0_vovv')),
        (-2, 1, 'am,ijmb->abij', ('l1', 'D2_ooov')),
        (4, 1, 'aeim,jebm->abij', ('l2', 'W_ovvo')),
        (4, 1, 'ai,jb->abij', ('l1', 'F_ov')),
        (2, 1, 'ijae,be->abij', ('v_oovv', 'G_vv')),
        (-2, 1, 'imab,mj->abij', ('v_oovv', 'G_oo')),
        (1, 2, 'efij,efab->abij', ('l2', 'v_vvvv')),
        (-1, 1, 'emij,emab->abij', ('X', 'v_vovv')),
        (1, 2, 'mnij,mnab->abij', ('Y', 'v_oovv')),
        (1, 1, 'abij,->abij', ('l2', 'E')),
    )),
)

H_R = (
    ('Y', 'oooo', (
        (1, 8, 'abij,mnab->mnij', ('r2', 'v_oovv')),
    )),
    ('X', 'vooo', (
        (-1, 4, 'abij,emab->emij', ('r2', 'v_vovv')),
        (1, 1, 'mnij,em->enij', ('Y', 't1')),
    )),
    ('G_oo', 'oo', (
        (-1, 2, 'imab,abij->mj', ('v_oovv', 'r2')),
        (-1, 1, 'mina,ai->mn', ('D2_ooov', 'r1')),
    )),
    ('G_vv', 'vv', (
        (1, 2, 'ijae,abij->be', ('v_oovv', 'r2')),
        (-1, 1, 'eifa,ai->ef', ('D0_vovv', 'r1')),
    )),
    ('s0', '', (
        (1, 4, 'ijab,abij->', ('v_oovv', 'r2')),
        (1, 1, 'ia,ai->', ('F_ov', 'r1')),
        (1, 1, ',->', ('r0', 'E')),
    )),
    ('s1', 'vo', (
        (1, 2, 'abij,ejab->ei', ('r2', 'D0_vovv')),
        (-1, 2, 'abij,ijmb->am', ('r2', 'D2_ooov')),
        (1, 1, 'abij,jb->ai', ('r2', 'F_ov')),
        (1, 1, 'ai,ea->ei', ('r1', 'F_vv')),
        (-1, 1, 'im,ai->am', ('F_oo', 'r1')),
        (1, 1, 'ieam,ai->em', ('W_ovvo', 'r1')),
        (1, 1, 'ai,->ai', ('r1', 'E')),
        (1, 1, ',ai->ai', ('r0', 'O1')),
    )),
    ('s2', 'vvoo', (
        (2, 1, 'abij,eb->aeij', ('r2', 'F_vv')),
        (-2, 1, 'abij,jm->abim', ('r2', 'F_oo')),
        (1, 2, 'abij,ijmn->abmn', ('r2', 'W_oooo')),
        (4, 1, 'abij,jebm->aeim', ('r2', 'W_ovvo')),
        (1, 2, 'abij,efab->efij', ('r2', 'v_vvvv')),
        (1, 1, 'abij,->abij', ('r2', 'E')),
        (2, 1, 'ai,efam->efim', ('r1', 'W_vvvo')),
        (-2, 1, 'iemn,ai->aemn', ('W_ovoo', 'r1')),
        (4, 1, 'ai,bj->abij', ('r1', 'O1')),
        (1, 1, ',abij->abij', ('r0', 'O2')),
        (2, 1, 'mnij,efmn->efij', ('Y', 't2')),
        (4, 1, 'emij,fm->efij', ('X', 't1')),
        (2, 1, 'abmj,mi->abij', ('t2', 'G_oo')),
        (-2, 1, 'ae,ebij->abij', ('G_vv', 't2')),
    )),
)

B_FIXED = (
    ('d_ov', 'ov', (
        (1, 1, 'me->me', ('b_ov',)),
    )),
    ('d_vv', 'vv', (
        (1, 1, 'ae->ae', ('b_vv',)),
        (-1, 1, 'am,me->ae', ('t1', 'd_ov')),
    )),
    ('d_oo', 'oo', (
        (1, 1, 'mi->mi', ('b_oo',)),
        (1, 1, 'ei,me->mi', ('t1', 'd_ov')),
    )),
    ('F_vv', 'vv', (
        (1, 1, 'ae->ae', ('d_vv',)),
    )),
    ('F_oo', 'oo', (
        (1, 1, 'mi->mi', ('d_oo',)),
    )),
    ('F_ov', 'ov', (
        (1, 1, 'me->me', ('d_ov',)),
    )),
    ('E', '', (
        (1, 1, 'ii->', ('b_oo',)),
        (1, 1, 'me,em->', ('b_ov', 't1')),
    )),
    ('O1', 'vo', (
        (1, 1, 'ai->ai', ('b_vo',)),
        (1, 1, 'ae,ei->ai', ('b_vv', 't1')),
        (-1, 1, 'am,mi->ai', ('t1', 'F_oo')),
        (1, 1, 'me,aeim->ai', ('F_ov', 't2')),
    )),
    ('O2', 'vvoo', (
        (1, 1, 'aeij,be->abij', ('t2', 'F_vv')),
        (1, 1, 'beji,ae->abij', ('t2', 'F_vv')),
        (-1, 1, 'abim,mj->abij', ('t2', 'F_oo')),
        (-1, 1, 'bajm,mi->abij', ('t2', 'F_oo')),
    )),
)

B_L = (
    ('G_vv', 'vv', (
        (-1, 2, 'abij,ebij->ae', ('l2', 't2')),
    )),
    ('G_oo', 'oo', (
        (1, 2, 'abmj,abij->mi', ('t2', 'l2')),
    )),
    ('s0', '', (
        (1, 1, ',->', ('l0', 'E')),
        (1, 1, 'ai,ai->', ('l1', 'O1')),
        (1, 4, 'abij,abij->', ('l2', 'O2')),
    )),
    ('s1', 'vo', (
        (1, 1, 'ia,->ai', ('F_ov', 'l0')),
        (1, 1, 'ei,ea->ai', ('l1', 'F_vv')),
        (-1, 1, 'im,am->ai', ('F_oo', 'l1')),
        (1, 1, 'ai,->ai', ('l1', 'E')),
        (1, 1, 'abij,bj->ai', ('l2', 'O1')),
        (-1, 1, 'na,ni->ai', ('F_ov', 'G_oo')),
        (1, 1, 'af,if->ai', ('G_vv', 'F_ov')),
    )),
    ('s2', 'vvoo', (
        (2, 1, 'aeij,eb->abij', ('l2', 'F_vv')),
        (-2, 1, 'abim,jm->abij', ('l2', 'F_oo')),
        (4, 1, 'ai,jb->abij', ('l1', 'F_ov')),
        (1, 1, 'abij,->abij', ('l2', 'E')),
    )),
)

B_R = (
    ('G_oo', 'oo', (
        (-1, 1, 'na,ai->ni', ('F_ov', 'r1')),
    )),
    ('G_vv', 'vv', (
        (1, 1, 'ai,if->af', ('r1', 'F_ov')),
    )),
    ('s0', '', (
        (1, 1, 'ia,ai->', ('F_ov', 'r1')),
        (1, 1, ',->', ('r0', 'E')),
    )),
    ('s1', 'vo', (
        (1, 1, 'abij,jb->ai', ('r2', 'F_ov')),
        (1, 1, 'ai,ea->ei', ('r1', 'F_vv')),
        (-1, 1, 'im,ai->am', ('F_oo', 'r1')),
        (1, 1, 'ai,->ai', ('r1', 'E')),
        (1, 1, ',ai->ai', ('r0', 'O1')),
    )),
    ('s2', 'vvoo', (
        (2, 1, 'abij,eb->aeij', ('r2', 'F_vv')),
        (-2, 1, 'abij,jm->abim', ('r2', 'F_oo')),
        (1, 1, 'abij,->abij', ('r2', 'E')),
        (4, 1, 'ai,bj->abij', ('r1', 'O1')),
        (1, 1, ',abij->abij', ('r0', 'O2')),
        (2, 1, 'abmj,mi->abij', ('t2', 'G_oo')),
        (-2, 1, 'ae,ebij->abij', ('G_vv', 't2')),
    )),
)
