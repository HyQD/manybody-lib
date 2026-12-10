"""Generated original-integral RCCSDT intermediate and residual contractions.

Regenerate with symbolic_derivations/closed_shell/generate_rccsdt_optimized_contractions.py --method ccsdt.
"""


RIGHT_INTERMEDIATES = (
    (
        'B_vvoo', 'vvoo', (
            (2, 1, 'abcd->abcd', ('t2',)),
            (-1, 1, 'abdc->abcd', ('t2',)),
        ),
    ),
    (
        'f_dressed_ov', 'ov', (
            (1, 1, 'ab->ab', ('f_ov',)),
            (2, 1, 'cd,adbc->ab', ('t1', 'u_oovv')),
            (-1, 1, 'cd,adcb->ab', ('t1', 'u_oovv')),
        ),
    ),
    (
        'u_dressed_ovvv', 'ovvv', (
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_ovvv',)),
        ),
    ),
    (
        'u_dressed_ooov', 'ooov', (
            (1, 1, 'ec,abed->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_ooov',)),
        ),
    ),
    (
        'u_dressed_oovo', 'oovo', (
            (1, 1, 'ed,abce->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_oovo',)),
        ),
    ),
    (
        'L_ooov', 'ooov', (
            (2, 1, 'abcd->abcd', ('u_dressed_ooov',)),
            (-1, 1, 'abdc->abcd', ('u_dressed_oovo',)),
        ),
    ),
    (
        'f_dressed_vo', 'vo', (
            (-1, 1, 'cb,ac->ab', ('f_oo', 't1')),
            (-1, 1, 'cd,ac,db->ab', ('f_ov', 't1', 't1')),
            (1, 1, 'ab->ab', ('f_vo',)),
            (1, 1, 'ac,cb->ab', ('f_vv', 't1')),
            (-2, 1, 'ac,de,fb,ecdf->ab', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ac,de,fb,ecfd->ab', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ac,de,ecbd->ab', ('t1', 't1', 'u_ooov')),
            (-2, 1, 'ac,de,ecdb->ab', ('t1', 't1', 'u_oovo')),
            (2, 1, 'cd,eb,dace->ab', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'cd,eb,daec->ab', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'cd,dabc->ab', ('t1', 'u_ovov')),
            (2, 1, 'cd,dacb->ab', ('t1', 'u_ovvo')),
        ),
    ),
    (
        'triples_W_1_oovv', 'oovv', (
            (1, 1, 'ijab->ijab', ('u_oovv',)),
            (-1, 2, 'ijba->ijab', ('u_oovv',)),
        ),
    ),
    (
        'L_oovv', 'oovv', (
            (2, 1, 'abcd->abcd', ('u_oovv',)),
            (-1, 1, 'abdc->abcd', ('u_oovv',)),
        ),
    ),
    (
        'u_dressed_ovvo', 'ovvo', (
            (-1, 1, 'be,fd,aecf->abcd', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oovo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ovvv')),
            (1, 1, 'abcd->abcd', ('u_ovvo',)),
        ),
    ),
    (
        'W_ovvo', 'ovvo', (
            (1, 1, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 1, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'Wr_ovvo', 'ovvo', (
            (-1, 2, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (1, 1, 'mbej->mbej', ('W_ovvo',)),
            (1, 2, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
        ),
    ),
    (
        'f_dressed_oo', 'oo', (
            (1, 1, 'ab->ab', ('f_oo',)),
            (1, 1, 'ac,cb->ab', ('f_ov', 't1')),
            (-1, 1, 'cd,eb,adce->ab', ('t1', 't1', 'u_oovv')),
            (2, 1, 'cd,eb,adec->ab', ('t1', 't1', 'u_oovv')),
            (2, 1, 'cd,adbc->ab', ('t1', 'u_ooov')),
            (-1, 1, 'cd,adcb->ab', ('t1', 'u_oovo')),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mabc,bcia->mi', ('L_oovv', 't2')),
            (1, 1, 'mi->mi', ('f_dressed_oo',)),
        ),
    ),
    (
        'f_dressed_vv', 'vv', (
            (-1, 1, 'cb,ac->ab', ('f_ov', 't1')),
            (1, 1, 'ab->ab', ('f_vv',)),
            (1, 1, 'ac,de,ecbd->ab', ('t1', 't1', 'u_oovv')),
            (-2, 1, 'ac,de,ecdb->ab', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'cd,dabc->ab', ('t1', 'u_ovvv')),
            (2, 1, 'cd,dacb->ab', ('t1', 'u_ovvv')),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (1, 1, 'ae->ae', ('f_dressed_vv',)),
        ),
    ),
    (
        'u_dressed_ovov', 'ovov', (
            (-1, 1, 'be,fc,aefd->abcd', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_ooov')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_ovvv')),
            (1, 1, 'abcd->abcd', ('u_ovov',)),
        ),
    ),
    (
        'W_ovov', 'ovov', (
            (-1, 1, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (1, 1, 'mbje->mbje', ('u_dressed_ovov',)),
        ),
    ),
    (
        'Wr_ovov', 'ovov', (
            (-1, 1, 'mbje->mbje', ('W_ovov',)),
            (-1, 2, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_2_ooov', 'ooov', (
            (1, 1, 'ijka->ijka', ('u_dressed_ooov',)),
            (-1, 2, 'ijak->ijka', ('u_dressed_oovo',)),
        ),
    ),
    (
        'triples_W_3_vovv', 'vovv', (
            (1, 1, 'iabc->aibc', ('u_dressed_ovvv',)),
            (-2, 1, 'iacb->aibc', ('u_dressed_ovvv',)),
        ),
    ),
    (
        'u_dressed_oooo', 'oooo', (
            (1, 1, 'ec,fd,abef->abcd', ('t1', 't1', 'u_oovv')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_oovo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ooov')),
            (1, 1, 'abcd->abcd', ('u_oooo',)),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_dressed_oooo',)),
        ),
    ),
    (
        'u_dressed_vvoo', 'vvoo', (
            (1, 1, 'ae,bf,gc,hd,efgh->abcd', ('t1', 't1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ae,bf,gc,efgd->abcd', ('t1', 't1', 't1', 'u_oovo')),
            (1, 1, 'ae,bf,gd,efcg->abcd', ('t1', 't1', 't1', 'u_ooov')),
            (1, 1, 'ae,bf,efcd->abcd', ('t1', 't1', 'u_oooo')),
            (-1, 1, 'ae,fc,gd,ebfg->abcd', ('t1', 't1', 't1', 'u_ovvv')),
            (-1, 1, 'ae,fc,ebfd->abcd', ('t1', 't1', 'u_ovvo')),
            (-1, 1, 'ae,fd,ebcf->abcd', ('t1', 't1', 'u_ovov')),
            (-1, 1, 'ae,ebcd->abcd', ('t1', 'u_ovoo')),
            (-1, 1, 'be,fc,gd,eagf->abcd', ('t1', 't1', 't1', 'u_ovvv')),
            (-1, 1, 'be,fc,eadf->abcd', ('t1', 't1', 'u_ovov')),
            (-1, 1, 'be,fd,eafc->abcd', ('t1', 't1', 'u_ovvo')),
            (-1, 1, 'be,eadc->abcd', ('t1', 'u_ovoo')),
            (1, 1, 'ec,fd,abef->abcd', ('t1', 't1', 'u_vvvv')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_vvvo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_vvov')),
            (1, 1, 'abcd->abcd', ('u_vvoo',)),
        ),
    ),
    (
        'triples_F_1_oo', 'oo', (
            (1, 1, 'ij->ij', ('f_dressed_oo',)),
            (2, 1, 'abjc,icab->ij', ('t2', 'u_oovv')),
            (-1, 1, 'abjc,icba->ij', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_6_oooo', 'oooo', (
            (1, 1, 'abkl,ijab->ijkl', ('t2', 'u_oovv')),
            (-1, 5, 'abkl,ijba->ijkl', ('t2', 'u_oovv')),
            (1, 1, 'ijkl->ijkl', ('u_dressed_oooo',)),
            (-1, 5, 'ijlk->ijkl', ('u_dressed_oooo',)),
        ),
    ),
    (
        'triples_F_2_vv', 'vv', (
            (1, 1, 'ab->ab', ('f_dressed_vv',)),
            (-2, 1, 'acde,debc->ab', ('t2', 'u_oovv')),
            (1, 1, 'acde,decb->ab', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_5_voov', 'voov', (
            (1, 1, 'acjd,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acjd,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idbc->aijb', ('t2', 'u_oovv')),
            (1, 4, 'acdj,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 4, 'iajb->aijb', ('u_dressed_ovov',)),
            (1, 2, 'iabj->aijb', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'u_dressed_ovoo', 'ovoo', (
            (-1, 1, 'be,fc,gd,aefg->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (-1, 1, 'be,fc,aefd->abcd', ('t1', 't1', 'u_oovo')),
            (-1, 1, 'be,fd,aecf->abcd', ('t1', 't1', 'u_ooov')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oooo')),
            (1, 1, 'ec,fd,abef->abcd', ('t1', 't1', 'u_ovvv')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_ovvo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ovov')),
            (1, 1, 'abcd->abcd', ('u_ovoo',)),
        ),
    ),
    (
        'triples_W_7_vooo', 'vooo', (
            (1, 1, 'ib,abjk->aijk', ('f_dressed_ov', 't2')),
            (-5, 1, 'ib,abkj->aijk', ('f_dressed_ov', 't2')),
            (2, 1, 'abjc,ickb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abjc,icbk->aijk', ('t2', 'u_dressed_oovo')),
            (-10, 1, 'abkc,icjb->aijk', ('t2', 'u_dressed_ooov')),
            (5, 1, 'abkc,icbj->aijk', ('t2', 'u_dressed_oovo')),
            (-1, 1, 'abcj,ickb->aijk', ('t2', 'u_dressed_ooov')),
            (5, 1, 'abcj,icbk->aijk', ('t2', 'u_dressed_oovo')),
            (5, 1, 'abck,icjb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abck,icbj->aijk', ('t2', 'u_dressed_oovo')),
            (-5, 1, 'bcjk,iabc->aijk', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bcjk,iacb->aijk', ('t2', 'u_dressed_ovvv')),
            (-5, 1, 'iajk->aijk', ('u_dressed_ovoo',)),
            (1, 1, 'iakj->aijk', ('u_dressed_ovoo',)),
        ),
    ),
    (
        'triples_W_8_vooo', 'vooo', (
            (1, 1, 'ib,abjk->aijk', ('f_dressed_ov', 't2')),
            (1, 1, 'ib,abkj->aijk', ('f_dressed_ov', 't2')),
            (2, 1, 'abjc,ickb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abjc,icbk->aijk', ('t2', 'u_dressed_oovo')),
            (2, 1, 'abkc,icjb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abkc,icbj->aijk', ('t2', 'u_dressed_oovo')),
            (-1, 1, 'abcj,ickb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abcj,icbk->aijk', ('t2', 'u_dressed_oovo')),
            (-1, 1, 'abck,icjb->aijk', ('t2', 'u_dressed_ooov')),
            (-1, 1, 'abck,icbj->aijk', ('t2', 'u_dressed_oovo')),
            (1, 1, 'bcjk,iabc->aijk', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bcjk,iacb->aijk', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'iajk->aijk', ('u_dressed_ovoo',)),
            (1, 1, 'iakj->aijk', ('u_dressed_ovoo',)),
        ),
    ),
    (
        'triples_W3_4_vooooo', 'vooooo', (
            (1, 1, 'abkl,ijmb->aijklm', ('t2', 'u_dressed_ooov')),
            (1, 1, 'abkl,ijbm->aijklm', ('t2', 'u_dressed_oovo')),
            (1, 1, 'abkm,ijlb->aijklm', ('t2', 'u_dressed_ooov')),
            (1, 1, 'abkm,ijbl->aijklm', ('t2', 'u_dressed_oovo')),
            (1, 1, 'abmk,ijlb->aijklm', ('t2', 'u_dressed_ooov')),
            (-5, 1, 'abmk,ijbl->aijklm', ('t2', 'u_dressed_oovo')),
        ),
    ),
    (
        'u_dressed_vvov', 'vvov', (
            (1, 1, 'ae,bf,gc,efgd->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ae,bf,efcd->abcd', ('t1', 't1', 'u_ooov')),
            (-1, 1, 'ae,fc,ebfd->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'ae,ebcd->abcd', ('t1', 'u_ovov')),
            (-1, 1, 'be,fc,eadf->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'be,eadc->abcd', ('t1', 'u_ovvo')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_vvvv')),
            (1, 1, 'abcd->abcd', ('u_vvov',)),
        ),
    ),
    (
        'u_dressed_vvvo', 'vvvo', (
            (1, 1, 'ae,bf,gd,efcg->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ae,bf,efcd->abcd', ('t1', 't1', 'u_oovo')),
            (-1, 1, 'ae,fd,ebcf->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'ae,ebcd->abcd', ('t1', 'u_ovvo')),
            (-1, 1, 'be,fd,eafc->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'be,eadc->abcd', ('t1', 'u_ovov')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_vvvv')),
            (1, 1, 'abcd->abcd', ('u_vvvo',)),
        ),
    ),
    (
        'triples_W_10_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (-5, 1, 'adei,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (-5, 1, 'bdie,eacd->abic', ('t2', 'u_dressed_ovvv')),
            (10, 1, 'bdie,eadc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_dressed_ovvv')),
            (-5, 1, 'bdei,eadc->abic', ('t2', 'u_dressed_ovvv')),
            (-1, 1, 'abic->abic', ('u_dressed_vvov',)),
            (5, 1, 'abci->abic', ('u_dressed_vvvo',)),
        ),
    ),
    (
        'triples_W3_8_vvooov', 'vvooov', (
            (1, 1, 'adkj,ibcd->abijkc', ('t2', 'u_dressed_ovvv')),
            (-1, 2, 'adkj,ibdc->abijkc', ('t2', 'u_dressed_ovvv')),
        ),
    ),
    (
        'triples_W_13_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'adei,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdei,eadc->abic', ('t2', 'u_dressed_ovvv')),
            (-1, 1, 'abic->abic', ('u_dressed_vvov',)),
            (-1, 1, 'abci->abic', ('u_dressed_vvvo',)),
        ),
    ),
    (
        'triples_W_14_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'adei,ebcd->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdie,eacd->abic', ('t2', 'u_dressed_ovvv')),
            (-2, 1, 'bdie,eadc->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'bdei,eadc->abic', ('t2', 'u_dressed_ovvv')),
            (-1, 1, 'abic->abic', ('u_dressed_vvov',)),
            (-1, 1, 'abci->abic', ('u_dressed_vvvo',)),
        ),
    ),
    (
        'triples_W_18_oooo', 'oooo', (
            (1, 1, 'ijkl->ijkl', ('u_dressed_oooo',)),
            (1, 1, 'ijlk->ijkl', ('u_dressed_oooo',)),
        ),
    ),
    (
        'triples_W_17_oooo', 'oooo', (
            (1, 1, 'abkl,ijab->ijkl', ('t2', 'u_oovv')),
            (1, 1, 'abkl,ijba->ijkl', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_19_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_dressed_ovov',)),
            (-2, 1, 'iabj->aijb', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'triples_W_20_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_dressed_ovov',)),
            (-5, 1, 'iabj->aijb', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'triples_W_21_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_dressed_ovov',)),
            (-1, 5, 'iabj->aijb', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'triples_W_22_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_dressed_ovov',)),
            (1, 1, 'iabj->aijb', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'triples_W_15_voov', 'voov', (
            (1, 1, 'acjd,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acjd,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idbc->aijb', ('t2', 'u_oovv')),
            (1, 4, 'acdj,idcb->aijb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_12_voov', 'voov', (
            (1, 1, 'acjd,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acjd,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idcb->aijb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W3_9_voooov', 'voooov', (
            (1, 1, 'ackl,ijbc->aijklb', ('t2', 'u_oovv')),
            (-2, 1, 'ackl,ijcb->aijklb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_11_voov', 'voov', (
            (1, 1, 'acjd,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acjd,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idbc->aijb', ('t2', 'u_oovv')),
            (1, 10, 'acdj,idcb->aijb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W3_5_voooov', 'voooov', (
            (1, 1, 'ackl,ijbc->aijklb', ('t2', 'u_oovv')),
            (-2, 1, 'ackl,ijcb->aijklb', ('t2', 'u_oovv')),
            (1, 1, 'aclk,ijbc->aijklb', ('t2', 'u_oovv')),
            (-2, 1, 'aclk,ijcb->aijklb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_16_voov', 'voov', (
            (1, 1, 'acjd,idbc->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acjd,idcb->aijb', ('t2', 'u_oovv')),
            (-1, 2, 'acdj,idbc->aijb', ('t2', 'u_oovv')),
            (5, 2, 'acdj,idcb->aijb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W3_6_voooov', 'voooov', (
            (1, 1, 'ackl,ijbc->aijklb', ('t2', 'u_oovv')),
            (-2, 1, 'ackl,ijcb->aijklb', ('t2', 'u_oovv')),
            (-1, 5, 'aclk,ijbc->aijklb', ('t2', 'u_oovv')),
            (2, 5, 'aclk,ijcb->aijklb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W3_10_voooov', 'voooov', (
            (1, 1, 'ackl,ijbc->aijklb', ('t2', 'u_oovv')),
            (1, 1, 'ackl,ijcb->aijklb', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W3_7_voooov', 'voooov', (
            (1, 1, 'ackl,ijbc->aijklb', ('t2', 'u_oovv')),
            (-5, 1, 'ackl,ijcb->aijklb', ('t2', 'u_oovv')),
            (1, 1, 'aclk,ijbc->aijklb', ('t2', 'u_oovv')),
            (1, 1, 'aclk,ijcb->aijklb', ('t2', 'u_oovv')),
        ),
    ),
)


RIGHT_SINGLES = (
    (1, 1, 'abic,cb->ai', ('B_vvoo', 'f_dressed_ov')),
    (1, 1, 'bcid,dacb->ai', ('B_vvoo', 'u_dressed_ovvv')),
    (-1, 1, 'bcid,adbc->ai', ('L_ooov', 't2')),
    (1, 1, 'ai->ai', ('f_dressed_vo',)),
    (2, 1, 'abcide,debc->ai', ('t3', 'triples_W_1_oovv')),
    (-2, 1, 'abcdie,debc->ai', ('t3', 'triples_W_1_oovv')),
)


RIGHT_DOUBLES_PAIR = (
    (1, 1, 'acid,dbcj->abij', ('B_vvoo', 'Wr_ovvo')),
    (-1, 1, 'ci,abcj->abij', ('F_oo', 't2')),
    (1, 1, 'ac,bcji->abij', ('F_vv', 't2')),
    (1, 1, 'caid,bdjc->abij', ('Wr_ovov', 't2')),
    (1, 1, 'cajd,bdci->abij', ('Wr_ovov', 't2')),
    (-1, 1, 'cd,abdicj->abij', ('f_dressed_ov', 't3')),
    (-2, 1, 'abcide,dejc->abij', ('t3', 'triples_W_2_ooov')),
    (1, 1, 'abcdei,decj->abij', ('t3', 'u_dressed_oovo')),
    (-1, 1, 'acdije,becd->abij', ('t3', 'triples_W_3_vovv')),
    (-1, 1, 'acdeij,ebcd->abij', ('t3', 'u_dressed_ovvv')),
)


RIGHT_DOUBLES = (
    (1, 1, 'cdij,abcd->abij', ('W_oooo', 't2')),
    (2, 1, 'cd,abdijc->abij', ('f_dressed_ov', 't3')),
    (1, 1, 'ac,bd,efij,cdef->abij', ('t1', 't1', 't2', 'u_oovv')),
    (-1, 1, 'ac,deij,cbde->abij', ('t1', 't2', 'u_ovvv')),
    (-1, 1, 'bc,deij,caed->abij', ('t1', 't2', 'u_ovvv')),
    (1, 1, 'cdij,abcd->abij', ('t2', 'u_vvvv')),
    (1, 1, 'abij->abij', ('u_dressed_vvoo',)),
)


RIGHT_TRIPLES = (

)


RIGHT_TRIPLES_GROUPS = (
    (
        ((2, 1, 0, 5, 4, 3), (0, 2, 1, 3, 5, 4)), (
            (5, 6, 'ad,be,cfgkij,defg->abcijk', ('t1', 't1', 't3', 'u_oovv')),
            (-1, 6, 'ad,be,cfgkij,degf->abcijk', ('t1', 't1', 't3', 'u_oovv')),
            (-5, 6, 'ad,cefkij,dbef->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 6, 'ad,cefkij,dbfe->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 6, 'bd,cefkij,daef->abcijk', ('t1', 't3', 'u_ovvv')),
            (-5, 6, 'bd,cefkij,dafe->abcijk', ('t1', 't3', 'u_ovvv')),
            (5, 6, 'abde,cfgkij,defg->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abde,cfgkij,degf->abcijk', ('t2', 't3', 'u_oovv')),
            (-5, 6, 'abcijd,dk->abcijk', ('t3', 'triples_F_1_oo')),
            (1, 6, 'abcjid,dk->abcijk', ('t3', 'triples_F_1_oo')),
            (5, 6, 'abcdek,deij->abcijk', ('t3', 'triples_W_6_oooo')),
            (5, 6, 'abdijk,cd->abcijk', ('t3', 'triples_F_2_vv')),
            (10, 3, 'abdije,cekd->abcijk', ('t3', 'triples_W_5_voov')),
            (-1, 6, 'abdjik,cd->abcijk', ('t3', 'triples_F_2_vv')),
            (-2, 3, 'abdjie,cekd->abcijk', ('t3', 'triples_W_5_voov')),
            (5, 6, 'cdekij,abde->abcijk', ('t3', 'u_vvvv')),
            (-1, 6, 'cdekij,abed->abcijk', ('t3', 'u_vvvv')),
        ),
    ),
    (
        ((0, 2, 1, 3, 5, 4), (1, 0, 2, 4, 3, 5), (2, 0, 1, 5, 3, 4), (1, 2, 0, 4, 5, 3), (2, 1, 0, 5, 4, 3)), (
            (-1, 6, 'bd,ce,afgjik,defg->abcijk', ('t1', 't1', 't3', 'u_oovv')),
            (-1, 6, 'bd,ce,afgjik,degf->abcijk', ('t1', 't1', 't3', 'u_oovv')),
            (1, 6, 'bd,aefjik,dcef->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 6, 'bd,aefjik,dcfe->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 6, 'cd,aefjik,dbef->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 6, 'cd,aefjik,dbfe->abcijk', ('t1', 't3', 'u_ovvv')),
            (1, 3, 'abid,cefjkg,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abid,cefjkg,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (-5, 3, 'abid,cefkjg,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (5, 6, 'abid,cefkjg,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (5, 6, 'abid,cefgjk,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abid,cefgjk,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (1, 6, 'abid,cdjk->abcijk', ('t2', 'triples_W_7_vooo')),
            (1, 3, 'abjd,cefikg,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abjd,cefikg,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (1, 3, 'abjd,cefkig,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abjd,cefkig,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abjd,cefgik,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abjd,cefgik,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (1, 6, 'abjd,cdik->abcijk', ('t2', 'triples_W_8_vooo')),
            (1, 3, 'abkd,cefijg,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abkd,cefijg,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (1, 3, 'abkd,cefjig,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abkd,cefjig,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abkd,cefgij,dgef->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abkd,cefgij,dgfe->abcijk', ('t2', 't3', 'u_oovv')),
            (1, 6, 'abkd,cdij->abcijk', ('t2', 'triples_W_8_vooo')),
            (-1, 6, 'abde,cfgijk,defg->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abde,cfgijk,degf->abcijk', ('t2', 't3', 'u_oovv')),
            (-1, 6, 'abde,cdeijk->abcijk', ('t2', 'triples_W3_4_vooooo')),
            (1, 6, 'adij,bckd->abcijk', ('t2', 'triples_W_10_vvov')),
            (-1, 3, 'adie,bcejkd->abcijk', ('t2', 'triples_W3_8_vvooov')),
            (1, 6, 'adji,bckd->abcijk', ('t2', 'triples_W_13_vvov')),
            (1, 6, 'adjk,bcid->abcijk', ('t2', 'triples_W_14_vvov')),
            (1, 6, 'abcjkd,di->abcijk', ('t3', 'triples_F_1_oo')),
            (1, 6, 'abcjdk,di->abcijk', ('t3', 'triples_F_1_oo')),
            (-1, 6, 'abcjde,deik->abcijk', ('t3', 'triples_W_18_oooo')),
            (-1, 6, 'abckde,deij->abcijk', ('t3', 'triples_W_17_oooo')),
            (1, 6, 'abdike,cejd->abcijk', ('t3', 'triples_W_19_voov')),
            (1, 6, 'abdiej,cekd->abcijk', ('t3', 'triples_W_20_voov')),
            (-5, 6, 'abdiek,cejd->abcijk', ('t3', 'triples_W_21_voov')),
            (1, 6, 'abdjke,ceid->abcijk', ('t3', 'triples_W_19_voov')),
            (1, 6, 'abdjei,cekd->abcijk', ('t3', 'triples_W_22_voov')),
            (1, 6, 'abdjek,ceid->abcijk', ('t3', 'triples_W_22_voov')),
            (1, 6, 'abdkei,cejd->abcijk', ('t3', 'triples_W_22_voov')),
            (1, 6, 'abdkej,ceid->abcijk', ('t3', 'triples_W_22_voov')),
            (-1, 6, 'adejik,bcde->abcijk', ('t3', 'u_vvvv')),
            (-1, 6, 'adejik,bced->abcijk', ('t3', 'u_vvvv')),
            (-1, 6, 'bcdijk,ad->abcijk', ('t3', 'triples_F_2_vv')),
            (-1, 6, 'bcdikj,ad->abcijk', ('t3', 'triples_F_2_vv')),
            (-2, 3, 'bcdike,aejd->abcijk', ('t3', 'triples_W_15_voov')),
            (1, 3, 'bcdiek,aejd->abcijk', ('t3', 'triples_W_12_voov')),
            (-1, 6, 'bcdief,aefjkd->abcijk', ('t3', 'triples_W3_9_voooov')),
            (-5, 3, 'bcdjek,aeid->abcijk', ('t3', 'triples_W_11_voov')),
            (-2, 3, 'bcdkie,aejd->abcijk', ('t3', 'triples_W_15_voov')),
            (1, 3, 'bcdkei,aejd->abcijk', ('t3', 'triples_W_12_voov')),
            (1, 3, 'bcdkej,aeid->abcijk', ('t3', 'triples_W_12_voov')),
            (-1, 6, 'bcdkef,aefijd->abcijk', ('t3', 'triples_W3_5_voooov')),
            (1, 3, 'bcdeik,aejd->abcijk', ('t3', 'triples_W_12_voov')),
            (-1, 6, 'bcdeif,aefjkd->abcijk', ('t3', 'triples_W3_9_voooov')),
            (1, 3, 'bcdeki,aejd->abcijk', ('t3', 'triples_W_16_voov')),
            (5, 6, 'bcdekf,aefijd->abcijk', ('t3', 'triples_W3_6_voooov')),
            (-1, 6, 'bcdefi,aefjkd->abcijk', ('t3', 'triples_W3_10_voooov')),
            (-1, 6, 'bcdefk,aefijd->abcijk', ('t3', 'triples_W3_7_voooov')),
        ),
    ),
)


LEFT_INTERMEDIATES = (
    (
        'L_oovv', 'oovv', (
            (2, 1, 'abcd->abcd', ('u_oovv',)),
            (-1, 1, 'abdc->abcd', ('u_oovv',)),
        ),
    ),
    (
        'f_dressed_oo', 'oo', (
            (1, 1, 'ab->ab', ('f_oo',)),
            (1, 1, 'ac,cb->ab', ('f_ov', 't1')),
            (-1, 1, 'cd,eb,adce->ab', ('t1', 't1', 'u_oovv')),
            (2, 1, 'cd,eb,adec->ab', ('t1', 't1', 'u_oovv')),
            (2, 1, 'cd,adbc->ab', ('t1', 'u_ooov')),
            (-1, 1, 'cd,adcb->ab', ('t1', 'u_oovo')),
        ),
    ),
    (
        'F_oo', 'oo', (
            (1, 1, 'mabc,bcia->mi', ('L_oovv', 't2')),
            (1, 1, 'mi->mi', ('f_dressed_oo',)),
        ),
    ),
    (
        'f_dressed_vv', 'vv', (
            (-1, 1, 'cb,ac->ab', ('f_ov', 't1')),
            (1, 1, 'ab->ab', ('f_vv',)),
            (1, 1, 'ac,de,ecbd->ab', ('t1', 't1', 'u_oovv')),
            (-2, 1, 'ac,de,ecdb->ab', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'cd,dabc->ab', ('t1', 'u_ovvv')),
            (2, 1, 'cd,dacb->ab', ('t1', 'u_ovvv')),
        ),
    ),
    (
        'F_vv', 'vv', (
            (-1, 1, 'bced,adbc->ae', ('L_oovv', 't2')),
            (1, 1, 'ae->ae', ('f_dressed_vv',)),
        ),
    ),
    (
        'G_oo', 'oo', (
            (1, 1, 'abic,abmc->mi', ('l2', 't2')),
        ),
    ),
    (
        'u_dressed_ooov', 'ooov', (
            (1, 1, 'ec,abed->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_ooov',)),
        ),
    ),
    (
        'u_dressed_oovo', 'oovo', (
            (1, 1, 'ed,abce->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_oovo',)),
        ),
    ),
    (
        'L_oovo', 'oovo', (
            (-1, 1, 'abdc->abcd', ('u_dressed_ooov',)),
            (2, 1, 'abcd->abcd', ('u_dressed_oovo',)),
        ),
    ),
    (
        'G_vv', 'vv', (
            (-1, 1, 'abcd,ebcd->ae', ('l2', 't2')),
        ),
    ),
    (
        'u_dressed_ovvv', 'ovvv', (
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oovv')),
            (1, 1, 'abcd->abcd', ('u_ovvv',)),
        ),
    ),
    (
        'L_ovvv', 'ovvv', (
            (2, 1, 'abcd->abcd', ('u_dressed_ovvv',)),
            (-1, 1, 'abdc->abcd', ('u_dressed_ovvv',)),
        ),
    ),
    (
        'L_ooov', 'ooov', (
            (2, 1, 'abcd->abcd', ('u_dressed_ooov',)),
            (-1, 1, 'abdc->abcd', ('u_dressed_oovo',)),
        ),
    ),
    (
        'f_dressed_ov', 'ov', (
            (1, 1, 'ab->ab', ('f_ov',)),
            (2, 1, 'cd,adbc->ab', ('t1', 'u_oovv')),
            (-1, 1, 'cd,adcb->ab', ('t1', 'u_oovv')),
        ),
    ),
    (
        'u_dressed_ovoo', 'ovoo', (
            (-1, 1, 'be,fc,gd,aefg->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (-1, 1, 'be,fc,aefd->abcd', ('t1', 't1', 'u_oovo')),
            (-1, 1, 'be,fd,aecf->abcd', ('t1', 't1', 'u_ooov')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oooo')),
            (1, 1, 'ec,fd,abef->abcd', ('t1', 't1', 'u_ovvv')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_ovvo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ovov')),
            (1, 1, 'abcd->abcd', ('u_ovoo',)),
        ),
    ),
    (
        'W_ovoo', 'ovoo', (
            (1, 1, 'maic,bcja->mbij', ('L_ooov', 't2')),
            (1, 1, 'ma,baji->mbij', ('f_dressed_ov', 't2')),
            (-1, 1, 'baci,mcaj->mbij', ('t2', 'u_dressed_oovo')),
            (-1, 1, 'bacj,mcia->mbij', ('t2', 'u_dressed_ooov')),
            (1, 1, 'acij,mbac->mbij', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'mbij->mbij', ('u_dressed_ovoo',)),
        ),
    ),
    (
        'u_dressed_ovov', 'ovov', (
            (-1, 1, 'be,fc,aefd->abcd', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_ooov')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_ovvv')),
            (1, 1, 'abcd->abcd', ('u_ovov',)),
        ),
    ),
    (
        'W_ovov', 'ovov', (
            (-1, 1, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (1, 1, 'mbje->mbje', ('u_dressed_ovov',)),
        ),
    ),
    (
        'u_dressed_ovvo', 'ovvo', (
            (-1, 1, 'be,fd,aecf->abcd', ('t1', 't1', 'u_oovv')),
            (-1, 1, 'be,aecd->abcd', ('t1', 'u_oovo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ovvv')),
            (1, 1, 'abcd->abcd', ('u_ovvo',)),
        ),
    ),
    (
        'W_ovvo', 'ovvo', (
            (1, 1, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 1, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_dressed_ovvo',)),
        ),
    ),
    (
        'u_dressed_vvvo', 'vvvo', (
            (1, 1, 'ae,bf,gd,efcg->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ae,bf,efcd->abcd', ('t1', 't1', 'u_oovo')),
            (-1, 1, 'ae,fd,ebcf->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'ae,ebcd->abcd', ('t1', 'u_ovvo')),
            (-1, 1, 'be,fd,eafc->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'be,eadc->abcd', ('t1', 'u_ovov')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_vvvv')),
            (1, 1, 'abcd->abcd', ('u_vvvo',)),
        ),
    ),
    (
        'W_vvvo', 'vvvo', (
            (1, 1, 'cade,bdic->abei', ('L_ovvv', 't2')),
            (-1, 1, 'ce,abci->abei', ('f_dressed_ov', 't2')),
            (1, 1, 'abcd,cdei->abei', ('t2', 'u_dressed_oovo')),
            (-1, 1, 'acdi,dbec->abei', ('t2', 'u_dressed_ovvv')),
            (-1, 1, 'bcdi,dace->abei', ('t2', 'u_dressed_ovvv')),
            (1, 1, 'abei->abei', ('u_dressed_vvvo',)),
        ),
    ),
    (
        'triples_D_1_vv', 'vv', (

        ),
    ),
    (
        'triples_D_2_oo', 'oo', (

        ),
    ),
    (
        'triples_Gamma_8_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_Gamma_9_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_D_3_vo', 'vo', (
            (1, 1, 'bcde,abcide->ai', ('l2', 't3')),
            (-1, 1, 'bcde,abcdie->ai', ('l2', 't3')),
        ),
    ),
    (
        'triples_D_4_vo', 'vo', (
            (1, 1, 'bcdefg,abef,cdig->ai', ('l3', 't2', 't2')),
            (1, 1, 'bcdefg,abef,cdgi->ai', ('l3', 't2', 't2')),
            (-5, 1, 'bcdefg,abfe,cdig->ai', ('l3', 't2', 't2')),
            (1, 1, 'bcdefg,abfe,cdgi->ai', ('l3', 't2', 't2')),
            (1, 1, 'bcdefg,abfg,cdie->ai', ('l3', 't2', 't2')),
            (1, 1, 'bcdefg,abfg,cdei->ai', ('l3', 't2', 't2')),
        ),
    ),
    (
        'triples_Gamma_1_ovoo', 'ovoo', (
            (1, 1, 'bcid,abckjd->iajk', ('l2', 't3')),
            (-1, 2, 'bcid,abcdjk->iajk', ('l2', 't3')),
        ),
    ),
    (
        'triples_Gamma_10_oooo', 'oooo', (

        ),
    ),
    (
        'triples_Gamma_11_oooo', 'oooo', (

        ),
    ),
    (
        'triples_Gamma_12_ovov', 'ovov', (

        ),
    ),
    (
        'triples_Gamma_13_ovov', 'ovov', (

        ),
    ),
    (
        'triples_Gamma_14_vvvo', 'vvvo', (
            (1, 1, 'cdefgh,abfg,deih->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,abfg,dehi->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,abgf,deih->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,abgf,dehi->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,abgh,deif->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,abgh,defi->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adif,begh->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adif,behg->abci', ('l3', 't2', 't2')),
            (1, 1, 'cdefgh,adig,befh->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adig,behf->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adih,befg->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adih,begf->abci', ('l3', 't2', 't2')),
            (1, 1, 'cdefgh,adfi,begh->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adfi,behg->abci', ('l3', 't2', 't2')),
            (-2, 1, 'cdefgh,adfg,beih->abci', ('l3', 't2', 't2')),
            (1, 1, 'cdefgh,adfg,behi->abci', ('l3', 't2', 't2')),
            (2, 5, 'cdefgh,adfh,beig->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adfh,begi->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adgi,befh->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adgi,behf->abci', ('l3', 't2', 't2')),
            (2, 5, 'cdefgh,adgf,beih->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adgf,behi->abci', ('l3', 't2', 't2')),
            (2, 5, 'cdefgh,adgh,beif->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adgh,befi->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adhi,befg->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adhi,begf->abci', ('l3', 't2', 't2')),
            (2, 5, 'cdefgh,adhf,beig->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adhf,begi->abci', ('l3', 't2', 't2')),
            (2, 5, 'cdefgh,adhg,beif->abci', ('l3', 't2', 't2')),
            (-1, 5, 'cdefgh,adhg,befi->abci', ('l3', 't2', 't2')),
        ),
    ),
    (
        'triples_Gamma_15_oovo', 'oovo', (

        ),
    ),
    (
        'u_dressed_oooo', 'oooo', (
            (1, 1, 'ec,fd,abef->abcd', ('t1', 't1', 'u_oovv')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_oovo')),
            (1, 1, 'ed,abce->abcd', ('t1', 'u_ooov')),
            (1, 1, 'abcd->abcd', ('u_oooo',)),
        ),
    ),
    (
        'triples_Gamma_16_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_Gamma_17_vovv', 'vovv', (

        ),
    ),
    (
        'triples_Gamma_18_ovvo', 'ovvo', (

        ),
    ),
    (
        'triples_Gamma_19_vovo', 'vovo', (

        ),
    ),
    (
        'triples_Gamma_2_ovoo', 'ovoo', (
            (1, 1, 'bcid,abckjd->iajk', ('l2', 't3')),
        ),
    ),
    (
        'triples_Gamma_3_vvvo', 'vvvo', (
            (1, 1, 'cdef,abdief->abci', ('l2', 't3')),
            (-2, 1, 'cdef,abdeif->abci', ('l2', 't3')),
            (1, 1, 'cdef,abdefi->abci', ('l2', 't3')),
        ),
    ),
    (
        'triples_Gamma_4_ovoo', 'ovoo', (
            (1, 1, 'bcdief,abje,cdkf->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,abje,cdfk->iajk', ('l3', 't2', 't2')),
            (-5, 1, 'bcdief,abej,cdkf->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,abej,cdfk->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,abef,cdkj->iajk', ('l3', 't2', 't2')),
            (10, 1, 'bcdief,acke,bdjf->iajk', ('l3', 't2', 't2')),
            (-2, 1, 'bcdief,acke,bdfj->iajk', ('l3', 't2', 't2')),
            (-2, 1, 'bcdief,ackf,bdje->iajk', ('l3', 't2', 't2')),
            (-2, 1, 'bcdief,ackf,bdej->iajk', ('l3', 't2', 't2')),
            (-5, 1, 'bcdief,acek,bdjf->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,acek,bdfj->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,acef,bdjk->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,acfk,bdje->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,acfk,bdej->iajk', ('l3', 't2', 't2')),
            (-5, 1, 'bcdief,acfe,bdjk->iajk', ('l3', 't2', 't2')),
        ),
    ),
    (
        'triples_Gamma_5_ovoo', 'ovoo', (
            (1, 1, 'bcdief,abje,cdkf->iajk', ('l3', 't2', 't2')),
            (1, 1, 'bcdief,abje,cdfk->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,abej,cdkf->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,abej,cdfk->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,abef,cdkj->iajk', ('l3', 't2', 't2')),
            (5, 2, 'bcdief,acke,bdjf->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acke,bdfj->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,ackf,bdje->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,ackf,bdej->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acek,bdjf->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acek,bdfj->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acef,bdjk->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acfk,bdje->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acfk,bdej->iajk', ('l3', 't2', 't2')),
            (-1, 2, 'bcdief,acfe,bdjk->iajk', ('l3', 't2', 't2')),
        ),
    ),
    (
        'triples_Gamma_6_ooov', 'ooov', (

        ),
    ),
    (
        'triples_Gamma_7_ooov', 'ooov', (

        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_dressed_oooo',)),
        ),
    ),
    (
        'u_dressed_vvov', 'vvov', (
            (1, 1, 'ae,bf,gc,efgd->abcd', ('t1', 't1', 't1', 'u_oovv')),
            (1, 1, 'ae,bf,efcd->abcd', ('t1', 't1', 'u_ooov')),
            (-1, 1, 'ae,fc,ebfd->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'ae,ebcd->abcd', ('t1', 'u_ovov')),
            (-1, 1, 'be,fc,eadf->abcd', ('t1', 't1', 'u_ovvv')),
            (-1, 1, 'be,eadc->abcd', ('t1', 'u_ovvo')),
            (1, 1, 'ec,abed->abcd', ('t1', 'u_vvvv')),
            (1, 1, 'abcd->abcd', ('u_vvov',)),
        ),
    ),
    (
        'triples_Gamma_21_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_Gamma_22_oovo', 'oovo', (

        ),
    ),
    (
        'triples_Gamma_25_ovvo', 'ovvo', (

        ),
    ),
    (
        'triples_Gamma3_1_ooovoo', 'ooovoo', (
            (1, 1, 'abcijk,bclm->ijkalm', ('l3', 't2')),
            (1, 1, 'bacijk,bclm->ijkalm', ('l3', 't2')),
            (1, 1, 'bcaijk,bclm->ijkalm', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_10_oovvoo', 'oovvoo', (

        ),
    ),
    (
        'triples_Gamma3_11_oovvoo', 'oovvoo', (

        ),
    ),
    (
        'triples_Gamma3_12_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'bdcije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'cbdije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'cbdije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'cdbije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'dbcije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'dbcije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'dcbije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'dcbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_13_ovovvo', 'ovovvo', (
            (1, 1, 'bcdije,adke->iajbck', ('l3', 't2')),
            (-1, 5, 'bcdije,adek->iajbck', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'bdcije,adek->iajbck', ('l3', 't2')),
            (-1, 5, 'cbdije,adke->iajbck', ('l3', 't2')),
            (-1, 5, 'cbdije,adek->iajbck', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->iajbck', ('l3', 't2')),
            (-1, 5, 'cdbije,adek->iajbck', ('l3', 't2')),
            (-1, 5, 'dbcije,adke->iajbck', ('l3', 't2')),
            (-1, 5, 'dbcije,adek->iajbck', ('l3', 't2')),
            (-1, 5, 'dcbije,adke->iajbck', ('l3', 't2')),
            (-1, 5, 'dcbije,adek->iajbck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_16_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'bdcije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bdcije,adek->ijabck', ('l3', 't2')),
            (-5, 1, 'cbdije,adke->ijabck', ('l3', 't2')),
            (5, 2, 'cbdije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'cdbije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'dbcije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'dbcije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'dcbije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'dcbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_17_ovovvo', 'ovovvo', (
            (1, 1, 'bcdije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'bcdije,adek->iajbck', ('l3', 't2')),
            (1, 1, 'bdcije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'bdcije,adek->iajbck', ('l3', 't2')),
            (-5, 1, 'cbdije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'cbdije,adek->iajbck', ('l3', 't2')),
            (1, 1, 'cdbije,adke->iajbck', ('l3', 't2')),
            (-5, 1, 'cdbije,adek->iajbck', ('l3', 't2')),
            (1, 1, 'dbcije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'dbcije,adek->iajbck', ('l3', 't2')),
            (1, 1, 'dcbije,adke->iajbck', ('l3', 't2')),
            (1, 1, 'dcbije,adek->iajbck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_2_ooovoo', 'ooovoo', (
            (1, 1, 'abcijk,bclm->ijkalm', ('l3', 't2')),
            (-1, 5, 'bacijk,bclm->ijkalm', ('l3', 't2')),
            (-1, 5, 'bcaijk,bclm->ijkalm', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_3_oovvov', 'oovvov', (
            (1, 1, 'bcdije,adke->ijabkc', ('l3', 't2')),
            (-1, 5, 'bcdije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'bdcije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'cbdije,adke->ijabkc', ('l3', 't2')),
            (-1, 5, 'cbdije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->ijabkc', ('l3', 't2')),
            (-1, 5, 'cdbije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'dbcije,adke->ijabkc', ('l3', 't2')),
            (-1, 5, 'dbcije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'dcbije,adke->ijabkc', ('l3', 't2')),
            (-1, 5, 'dcbije,adek->ijabkc', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_4_oovvov', 'oovvov', (
            (1, 1, 'bcdije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->ijabkc', ('l3', 't2')),
            (1, 10, 'bdcije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'cbdije,adke->ijabkc', ('l3', 't2')),
            (1, 10, 'cbdije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->ijabkc', ('l3', 't2')),
            (1, 10, 'cdbije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'dbcije,adke->ijabkc', ('l3', 't2')),
            (1, 10, 'dbcije,adek->ijabkc', ('l3', 't2')),
            (-1, 5, 'dcbije,adke->ijabkc', ('l3', 't2')),
            (1, 10, 'dcbije,adek->ijabkc', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_5_oovvoo', 'oovvoo', (

        ),
    ),
    (
        'triples_Gamma3_6_oovvoo', 'oovvoo', (

        ),
    ),
    (
        'triples_Gamma3_7_ooovoo', 'ooovoo', (
            (1, 1, 'abcijk,bclm->ijkalm', ('l3', 't2')),
            (-5, 1, 'bacijk,bclm->ijkalm', ('l3', 't2')),
            (1, 1, 'bcaijk,bclm->ijkalm', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_8_oovvov', 'oovvov', (
            (1, 1, 'bcdije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'bcdije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'bdcije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'bdcije,adek->ijabkc', ('l3', 't2')),
            (-5, 1, 'cbdije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'cbdije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'cdbije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'dbcije,adke->ijabkc', ('l3', 't2')),
            (-5, 1, 'dbcije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'dcbije,adke->ijabkc', ('l3', 't2')),
            (1, 1, 'dcbije,adek->ijabkc', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_9_oovvov', 'oovvov', (
            (1, 1, 'bcdije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'bdcije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'bdcije,adek->ijabkc', ('l3', 't2')),
            (-5, 1, 'cbdije,adke->ijabkc', ('l3', 't2')),
            (5, 2, 'cbdije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'cdbije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'dbcije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'dbcije,adek->ijabkc', ('l3', 't2')),
            (1, 1, 'dcbije,adke->ijabkc', ('l3', 't2')),
            (-1, 2, 'dcbije,adek->ijabkc', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma_23_oooo', 'oooo', (

        ),
    ),
    (
        'triples_Gamma_24_oooo', 'oooo', (

        ),
    ),
    (
        'triples_Gamma3_20_ooovoo', 'ooovoo', (
            (1, 1, 'bcaijk,bclm->ijkalm', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_21_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'cbdije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'cbdije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_23_ooovoo', 'ooovoo', (
            (1, 1, 'abcijk,bclm->ijkalm', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_24_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'bdcije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->ijabck', ('l3', 't2')),
            (1, 10, 'cdbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_25_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 5, 'bcdije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'bdcije,adke->ijabck', ('l3', 't2')),
            (1, 1, 'bdcije,adek->ijabck', ('l3', 't2')),
            (-1, 5, 'cdbije,adke->ijabck', ('l3', 't2')),
            (-1, 5, 'cdbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_26_oovvvo', 'oovvvo', (
            (1, 1, 'bdcije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bdcije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'cdbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_27_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bcdije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'bdcije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'bdcije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabck', ('l3', 't2')),
            (-1, 2, 'cdbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma3_28_oovvvo', 'oovvvo', (
            (1, 1, 'bcdije,adke->ijabck', ('l3', 't2')),
            (1, 1, 'bcdije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'bdcije,adke->ijabck', ('l3', 't2')),
            (1, 1, 'bdcije,adek->ijabck', ('l3', 't2')),
            (1, 1, 'cdbije,adke->ijabck', ('l3', 't2')),
            (1, 1, 'cdbije,adek->ijabck', ('l3', 't2')),
        ),
    ),
    (
        'triples_Gamma_26_oovo', 'oovo', (

        ),
    ),
    (
        'triples_Gamma_27_oovo', 'oovo', (

        ),
    ),
    (
        'triples_Gamma_28_oovo', 'oovo', (

        ),
    ),
    (
        'triples_Gamma_29_oovo', 'oovo', (

        ),
    ),
)


LEFT_SINGLES = (
    (-1, 1, 'ib,ab->ai', ('F_oo', 'l1')),
    (1, 1, 'ba,bi->ai', ('F_vv', 'l1')),
    (-1, 1, 'bc,ibac->ai', ('G_oo', 'L_oovo')),
    (-1, 1, 'bc,ibac->ai', ('G_vv', 'L_ovvv')),
    (-1, 1, 'ibcd,abcd->ai', ('W_ovoo', 'l2')),
    (-1, 1, 'ibca,bc->ai', ('W_ovov', 'l1')),
    (2, 1, 'ibac,bc->ai', ('W_ovvo', 'l1')),
    (1, 1, 'bcad,bcid->ai', ('W_vvvo', 'l2')),
    (2, 1, 'ia->ai', ('f_dressed_ov',)),
    (-5, 12, 'ib,ba->ai', ('f_dressed_ov', 'triples_D_1_vv')),
    (-5, 12, 'ba,ib->ai', ('f_dressed_ov', 'triples_D_2_oo')),
    (5, 6, 'bc,de,ifbd,ceaf->ai', ('t1', 't1', 'triples_Gamma_8_ovvv', 'u_oovv')),
    (-1, 6, 'bc,de,ifbd,cefa->ai', ('t1', 't1', 'triples_Gamma_9_ovvv', 'u_oovv')),
    (-5, 6, 'bc,idbe,cead->ai', ('t1', 'triples_Gamma_8_ovvv', 'u_ovvv')),
    (-5, 6, 'bc,ideb,ceda->ai', ('t1', 'triples_Gamma_8_ovvv', 'u_ovvv')),
    (1, 6, 'bc,idbe,ceda->ai', ('t1', 'triples_Gamma_9_ovvv', 'u_ovvv')),
    (1, 6, 'bc,ideb,cead->ai', ('t1', 'triples_Gamma_9_ovvv', 'u_ovvv')),
    (5, 6, 'bc,icab->ai', ('triples_D_1_vv', 'u_dressed_ovvv')),
    (-5, 12, 'bc,icba->ai', ('triples_D_1_vv', 'u_dressed_ovvv')),
    (5, 12, 'bc,icba->ai', ('triples_D_2_oo', 'u_dressed_ooov')),
    (-5, 6, 'bc,icab->ai', ('triples_D_2_oo', 'u_dressed_oovo')),
    (2, 1, 'bc,icab->ai', ('triples_D_3_vo', 'u_oovv')),
    (-1, 1, 'bc,icba->ai', ('triples_D_3_vo', 'u_oovv')),
    (1, 3, 'bc,icab->ai', ('triples_D_4_vo', 'u_oovv')),
    (-1, 6, 'bc,icba->ai', ('triples_D_4_vo', 'u_oovv')),
    (-2, 1, 'ibcd,cdab->ai', ('triples_Gamma_1_ovoo', 'u_oovv')),
    (-1, 6, 'ibcd,cdba->ai', ('triples_Gamma_10_oooo', 'u_dressed_ooov')),
    (5, 6, 'ibcd,cdab->ai', ('triples_Gamma_11_oooo', 'u_dressed_oovo')),
    (-5, 12, 'ibcd,cdab->ai', ('triples_Gamma_12_ovov', 'u_dressed_ovvv')),
    (5, 6, 'ibcd,cdba->ai', ('triples_Gamma_13_ovov', 'u_dressed_ovvv')),
    (5, 6, 'bcad,idbc->ai', ('triples_Gamma_14_vvvo', 'u_oovv')),
    (5, 6, 'bcad,idbc->ai', ('triples_Gamma_15_oovo', 'u_dressed_oooo')),
    (-5, 6, 'bcad,idbc->ai', ('triples_Gamma_16_ovvv', 'u_dressed_ovov')),
    (1, 6, 'bcad,idbc->ai', ('triples_Gamma_17_vovv', 'u_dressed_ovvo')),
    (-5, 6, 'bcad,idbc->ai', ('triples_Gamma_18_ovvo', 'u_dressed_ooov')),
    (5, 12, 'bcad,idbc->ai', ('triples_Gamma_19_vovo', 'u_dressed_oovo')),
    (1, 1, 'ibcd,cdba->ai', ('triples_Gamma_2_ovoo', 'u_oovv')),
    (1, 1, 'bcad,idbc->ai', ('triples_Gamma_3_vvvo', 'u_oovv')),
    (-1, 6, 'ibcd,cdab->ai', ('triples_Gamma_4_ovoo', 'u_oovv')),
    (1, 3, 'ibcd,cdba->ai', ('triples_Gamma_5_ovoo', 'u_oovv')),
    (-5, 6, 'ibcd,cdba->ai', ('triples_Gamma_6_ooov', 'u_dressed_ovov')),
    (1, 6, 'ibcd,cdab->ai', ('triples_Gamma_7_ooov', 'u_dressed_ovvo')),
    (5, 6, 'ibcd,cdab->ai', ('triples_Gamma_8_ovvv', 'u_vvvv')),
    (-1, 6, 'ibcd,cdba->ai', ('triples_Gamma_9_ovvv', 'u_vvvv')),
)


LEFT_DOUBLES_PAIR = (
    (-1, 1, 'ic,bajc->abij', ('F_oo', 'l2')),
    (1, 1, 'ca,cbij->abij', ('F_vv', 'l2')),
    (-1, 1, 'ci,jcba->abij', ('G_oo', 'L_oovv')),
    (1, 1, 'ac,ijcb->abij', ('G_vv', 'L_oovv')),
    (-1, 1, 'ijcb,ac->abij', ('L_ooov', 'l1')),
    (1, 1, 'icab,cj->abij', ('L_ovvv', 'l1')),
    (1, 2, 'ijcd,abcd->abij', ('W_oooo', 'l2')),
    (-1, 1, 'icda,bcjd->abij', ('W_ovov', 'l2')),
    (-1, 1, 'icdb,cajd->abij', ('W_ovov', 'l2')),
    (2, 1, 'icad,bcjd->abij', ('W_ovvo', 'l2')),
    (-1, 1, 'icbd,acjd->abij', ('W_ovvo', 'l2')),
    (2, 1, 'ia,bj->abij', ('f_dressed_ov', 'l1')),
    (-1, 1, 'ib,aj->abij', ('f_dressed_ov', 'l1')),
    (-1, 6, 'acdije,cdeb->abij', ('l3', 'u_dressed_vvov')),
    (5, 6, 'acdije,cdbe->abij', ('l3', 'u_dressed_vvvo')),
    (-1, 6, 'bcdije,cdea->abij', ('l3', 'u_dressed_vvov')),
    (-1, 6, 'bcdije,cdae->abij', ('l3', 'u_dressed_vvvo')),
    (-1, 6, 'cdaije,cdeb->abij', ('l3', 'u_dressed_vvov')),
    (-1, 6, 'cdaije,cdbe->abij', ('l3', 'u_dressed_vvvo')),
    (-5, 6, 'abcide,jcde->abij', ('l3', 'u_dressed_ovoo')),
    (1, 6, 'abcide,jced->abij', ('l3', 'u_dressed_ovoo')),
    (1, 6, 'bacide,jcde->abij', ('l3', 'u_dressed_ovoo')),
    (1, 6, 'bacide,jced->abij', ('l3', 'u_dressed_ovoo')),
    (1, 6, 'cabide,jcde->abij', ('l3', 'u_dressed_ovoo')),
    (1, 6, 'cabide,jced->abij', ('l3', 'u_dressed_ovoo')),
    (5, 12, 'ca,ijbc->abij', ('triples_D_1_vv', 'u_oovv')),
    (-5, 6, 'ca,ijcb->abij', ('triples_D_1_vv', 'u_oovv')),
    (5, 12, 'ic,jcab->abij', ('triples_D_2_oo', 'u_oovv')),
    (-5, 6, 'ic,jcba->abij', ('triples_D_2_oo', 'u_oovv')),
    (5, 6, 'icad,jdcb->abij', ('triples_Gamma_15_oovo', 'u_dressed_ooov')),
    (-5, 3, 'icad,jdbc->abij', ('triples_Gamma_15_oovo', 'u_dressed_oovo')),
    (5, 6, 'icbd,jdac->abij', ('triples_Gamma_15_oovo', 'u_dressed_oovo')),
    (5, 3, 'icad,jdbc->abij', ('triples_Gamma_16_ovvv', 'u_dressed_ovvv')),
    (-5, 6, 'icad,jdcb->abij', ('triples_Gamma_16_ovvv', 'u_dressed_ovvv')),
    (-5, 6, 'icbd,jdac->abij', ('triples_Gamma_16_ovvv', 'u_dressed_ovvv')),
    (5, 3, 'icad,jdbc->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (-5, 6, 'icad,jdcb->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (-5, 6, 'icbd,jdac->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (1, 6, 'icbd,jdca->abij', ('triples_Gamma_21_ovvv', 'u_dressed_ovvv')),
    (-1, 6, 'icbd,jdca->abij', ('triples_Gamma_22_oovo', 'u_dressed_ooov')),
    (5, 12, 'icbd,jdca->abij', ('triples_Gamma_25_ovvo', 'u_oovv')),
)


LEFT_DOUBLES = (
    (2, 1, 'ijab->abij', ('L_oovv',)),
    (1, 6, 'ic,jcab->abij', ('f_dressed_ov', 'triples_Gamma_21_ovvv')),
    (-5, 6, 'jc,icab->abij', ('f_dressed_ov', 'triples_Gamma_16_ovvv')),
    (1, 6, 'ca,ijbc->abij', ('f_dressed_ov', 'triples_Gamma_22_oovo')),
    (-5, 6, 'cb,ijac->abij', ('f_dressed_ov', 'triples_Gamma_15_oovo')),
    (1, 1, 'cdij,ce,df,efab->abij', ('l2', 't1', 't1', 'u_oovv')),
    (-1, 1, 'cdij,ce,edab->abij', ('l2', 't1', 'u_ovvv')),
    (-1, 1, 'cdij,de,ecba->abij', ('l2', 't1', 'u_ovvv')),
    (1, 1, 'cdij,cdef,efab->abij', ('l2', 't2', 'u_oovv')),
    (1, 1, 'cdij,cdab->abij', ('l2', 'u_vvvv')),
    (-5, 6, 'abcide,fgde,jcfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'abcide,fgde,jcgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'abcide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 3, 'abcide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'abcide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'abcide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'bacide,fgde,jcfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'bacide,fgde,jcgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'bacide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'bacide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'cabide,fgde,jcfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'cabide,fgde,jcgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'cabide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'cabide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'abcjde,fgde,icfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'abcjde,fgde,icgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'abcjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'abcjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 6, 'bacjde,fgde,icfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'bacjde,fgde,icgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'bacjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 3, 'bacjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'bacjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'bacjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'cabjde,fgde,icfg->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 6, 'cabjde,fgde,icgf->abij', ('l3', 't2', 'u_dressed_ovvv')),
    (1, 3, 'cabjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'cabjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'ijcade,decb->abij', ('triples_Gamma3_1_ooovoo', 'u_dressed_ooov')),
    (-1, 6, 'ijcbde,deca->abij', ('triples_Gamma3_1_ooovoo', 'u_dressed_ooov')),
    (1, 3, 'ijcbde,deac->abij', ('triples_Gamma3_10_oovvoo', 'u_oovv')),
    (-1, 6, 'ijcbde,deca->abij', ('triples_Gamma3_11_oovvoo', 'u_oovv')),
    (-5, 3, 'icdabe,jecd->abij', ('triples_Gamma3_12_oovvvo', 'u_dressed_ooov')),
    (5, 6, 'icdabe,jecd->abij', ('triples_Gamma3_13_ovovvo', 'u_dressed_oovo')),
    (1, 3, 'jcdabe,iecd->abij', ('triples_Gamma3_16_oovvvo', 'u_dressed_ooov')),
    (-1, 6, 'jcdabe,iecd->abij', ('triples_Gamma3_17_ovovvo', 'u_dressed_oovo')),
    (5, 6, 'ijcade,debc->abij', ('triples_Gamma3_2_ooovoo', 'u_dressed_oovo')),
    (-5, 6, 'ijcade,debc->abij', ('triples_Gamma3_3_oovvov', 'u_dressed_ovvv')),
    (5, 3, 'ijcade,decb->abij', ('triples_Gamma3_4_oovvov', 'u_dressed_ovvv')),
    (-5, 3, 'ijcade,debc->abij', ('triples_Gamma3_5_oovvoo', 'u_oovv')),
    (5, 6, 'ijcade,decb->abij', ('triples_Gamma3_6_oovvoo', 'u_oovv')),
    (-1, 6, 'ijcbde,deac->abij', ('triples_Gamma3_7_ooovoo', 'u_dressed_oovo')),
    (1, 6, 'ijcbde,deac->abij', ('triples_Gamma3_8_oovvov', 'u_dressed_ovvv')),
    (-1, 3, 'ijcbde,deca->abij', ('triples_Gamma3_9_oovvov', 'u_dressed_ovvv')),
    (5, 6, 'cdab,ijcd->abij', ('triples_Gamma_16_ovvv', 'u_dressed_ooov')),
    (-1, 6, 'cdab,ijcd->abij', ('triples_Gamma_17_vovv', 'u_dressed_oovo')),
    (5, 6, 'ijcd,cdab->abij', ('triples_Gamma_23_oooo', 'u_oovv')),
    (-1, 6, 'ijcd,cdba->abij', ('triples_Gamma_24_oooo', 'u_oovv')),
    (-5, 6, 'ijcd,cdba->abij', ('triples_Gamma_6_ooov', 'u_dressed_ovvv')),
    (1, 6, 'ijcd,cdab->abij', ('triples_Gamma_7_ooov', 'u_dressed_ovvv')),
)


LEFT_TRIPLES = (

)


LEFT_TRIPLES_GROUPS = (
    (
        ((2, 1, 0, 5, 4, 3), (0, 2, 1, 3, 5, 4)), (
            (-5, 6, 'kd,abcijd->abcijk', ('f_dressed_oo', 'l3')),
            (1, 6, 'kd,bacijd->abcijk', ('f_dressed_oo', 'l3')),
            (2, 1, 'kc,abij->abcijk', ('f_dressed_ov', 'l2')),
            (5, 6, 'dc,abdijk->abcijk', ('f_dressed_vv', 'l3')),
            (-1, 6, 'dc,badijk->abcijk', ('f_dressed_vv', 'l3')),
            (4, 1, 'ck,ijab->abcijk', ('l1', 'u_oovv')),
            (-2, 1, 'ck,ijba->abcijk', ('l1', 'u_oovv')),
            (-5, 3, 'abdijk,defg,fgce->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'abdijk,defg,fgec->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 3, 'badijk,defg,fgce->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'badijk,defg,fgec->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'decijk,df,eg,fgab->abcijk', ('l3', 't1', 't1', 'u_oovv')),
            (-1, 6, 'decijk,df,eg,fgba->abcijk', ('l3', 't1', 't1', 'u_oovv')),
            (-5, 6, 'decijk,df,feab->abcijk', ('l3', 't1', 'u_ovvv')),
            (1, 6, 'decijk,df,feba->abcijk', ('l3', 't1', 'u_ovvv')),
            (1, 6, 'decijk,ef,fdab->abcijk', ('l3', 't1', 'u_ovvv')),
            (-5, 6, 'decijk,ef,fdba->abcijk', ('l3', 't1', 'u_ovvv')),
            (5, 6, 'decijk,deab->abcijk', ('l3', 'u_vvvv')),
            (-1, 6, 'decijk,deba->abcijk', ('l3', 'u_vvvv')),
            (-5, 3, 'abcijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'abcijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (-5, 6, 'abdije,kdec->abcijk', ('l3', 'u_dressed_ovov')),
            (5, 3, 'abdije,kdce->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 3, 'bacijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'badije,kdec->abcijk', ('l3', 'u_dressed_ovov')),
            (-1, 3, 'badije,kdce->abcijk', ('l3', 'u_dressed_ovvo')),
            (5, 6, 'cabkde,fgde,ijfg->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'cabkde,fgde,ijgf->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'cabkde,ijde->abcijk', ('l3', 'u_dressed_oooo')),
            (-1, 6, 'cabkde,ijed->abcijk', ('l3', 'u_dressed_oooo')),
            (5, 6, 'ijkcde,deab->abcijk', ('triples_Gamma3_20_ooovoo', 'u_oovv')),
            (-1, 6, 'ijkcde,deba->abcijk', ('triples_Gamma3_20_ooovoo', 'u_oovv')),
            (10, 3, 'ijdabe,kecd->abcijk', ('triples_Gamma3_21_oovvvo', 'u_oovv')),
            (-5, 3, 'ijdabe,kedc->abcijk', ('triples_Gamma3_21_oovvvo', 'u_oovv')),
        ),
    ),
    (
        ((0, 2, 1, 3, 5, 4), (1, 0, 2, 4, 3, 5), (2, 0, 1, 5, 3, 4), (1, 2, 0, 4, 5, 3), (2, 1, 0, 5, 4, 3)), (
            (1, 6, 'id,abcjkd->abcijk', ('f_dressed_oo', 'l3')),
            (1, 6, 'id,acbjkd->abcijk', ('f_dressed_oo', 'l3')),
            (-1, 1, 'ib,acjk->abcijk', ('f_dressed_ov', 'l2')),
            (-1, 6, 'da,bcdijk->abcijk', ('f_dressed_vv', 'l3')),
            (-1, 6, 'da,bdcijk->abcijk', ('f_dressed_vv', 'l3')),
            (-2, 1, 'bi,jkac->abcijk', ('l1', 'u_oovv')),
            (1, 1, 'bi,jkca->abcijk', ('l1', 'u_oovv')),
            (-1, 1, 'adij,kdbc->abcijk', ('l2', 'u_dressed_ovvv')),
            (2, 1, 'adij,kdcb->abcijk', ('l2', 'u_dressed_ovvv')),
            (-1, 1, 'cdij,kdab->abcijk', ('l2', 'u_dressed_ovvv')),
            (-2, 1, 'abid,jkdc->abcijk', ('l2', 'u_dressed_ooov')),
            (1, 1, 'abid,jkcd->abcijk', ('l2', 'u_dressed_oovo')),
            (1, 1, 'bcid,jkad->abcijk', ('l2', 'u_dressed_oovo')),
            (1, 3, 'acdijk,defg,fgbe->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'acdijk,defg,fgeb->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 3, 'bcdijk,defg,fgae->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bcdijk,defg,fgea->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bdeijk,df,eg,fgac->abcijk', ('l3', 't1', 't1', 'u_oovv')),
            (-1, 6, 'bdeijk,df,eg,fgca->abcijk', ('l3', 't1', 't1', 'u_oovv')),
            (1, 6, 'bdeijk,df,feac->abcijk', ('l3', 't1', 'u_ovvv')),
            (1, 6, 'bdeijk,df,feca->abcijk', ('l3', 't1', 'u_ovvv')),
            (1, 6, 'bdeijk,ef,fdac->abcijk', ('l3', 't1', 'u_ovvv')),
            (1, 6, 'bdeijk,ef,fdca->abcijk', ('l3', 't1', 'u_ovvv')),
            (-1, 6, 'bdeijk,deac->abcijk', ('l3', 'u_vvvv')),
            (-1, 6, 'bdeijk,deca->abcijk', ('l3', 'u_vvvv')),
            (1, 3, 'acbijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'acbijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'acdije,kdeb->abcijk', ('l3', 'u_dressed_ovov')),
            (-5, 6, 'acdije,kdbe->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 6, 'adbije,kdec->abcijk', ('l3', 'u_dressed_ovov')),
            (-1, 3, 'adbije,kdce->abcijk', ('l3', 'u_dressed_ovvo')),
            (-5, 6, 'adcije,kdeb->abcijk', ('l3', 'u_dressed_ovov')),
            (1, 6, 'adcije,kdbe->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 3, 'bcaijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bcaijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'bcdije,kdea->abcijk', ('l3', 'u_dressed_ovov')),
            (1, 6, 'bcdije,kdae->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 6, 'bdaije,kdec->abcijk', ('l3', 'u_dressed_ovov')),
            (-1, 3, 'bdaije,kdce->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 6, 'bdcije,kdea->abcijk', ('l3', 'u_dressed_ovov')),
            (1, 6, 'bdcije,kdae->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 6, 'cdaije,kdeb->abcijk', ('l3', 'u_dressed_ovov')),
            (1, 6, 'cdaije,kdbe->abcijk', ('l3', 'u_dressed_ovvo')),
            (1, 6, 'cdbije,kdea->abcijk', ('l3', 'u_dressed_ovov')),
            (1, 6, 'cdbije,kdae->abcijk', ('l3', 'u_dressed_ovvo')),
            (-1, 6, 'bacide,fgde,jkfg->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacide,fgde,jkgf->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacide,jkde->abcijk', ('l3', 'u_dressed_oooo')),
            (-1, 6, 'bacide,jked->abcijk', ('l3', 'u_dressed_oooo')),
            (-1, 6, 'ijkbde,deac->abcijk', ('triples_Gamma3_23_ooovoo', 'u_oovv')),
            (-1, 6, 'ijkbde,deca->abcijk', ('triples_Gamma3_23_ooovoo', 'u_oovv')),
            (-5, 3, 'ijdace,kebd->abcijk', ('triples_Gamma3_24_oovvvo', 'u_oovv')),
            (5, 6, 'ijdace,kedb->abcijk', ('triples_Gamma3_25_oovvvo', 'u_oovv')),
            (-2, 3, 'ijdabe,kecd->abcijk', ('triples_Gamma3_26_oovvvo', 'u_oovv')),
            (1, 3, 'ijdabe,kedc->abcijk', ('triples_Gamma3_26_oovvvo', 'u_oovv')),
            (1, 3, 'ijdbce,kead->abcijk', ('triples_Gamma3_27_oovvvo', 'u_oovv')),
            (-1, 6, 'ijdbce,keda->abcijk', ('triples_Gamma3_28_oovvvo', 'u_oovv')),
            (5, 6, 'idab,jkcd->abcijk', ('triples_Gamma_16_ovvv', 'u_oovv')),
            (-5, 3, 'idab,jkdc->abcijk', ('triples_Gamma_16_ovvv', 'u_oovv')),
            (5, 6, 'ijad,kdbc->abcijk', ('triples_Gamma_26_oovo', 'u_oovv')),
            (-5, 3, 'ijad,kdcb->abcijk', ('triples_Gamma_26_oovo', 'u_oovv')),
            (-1, 6, 'ijbd,kdac->abcijk', ('triples_Gamma_27_oovo', 'u_oovv')),
            (1, 3, 'ijbd,kdca->abcijk', ('triples_Gamma_27_oovo', 'u_oovv')),
            (5, 6, 'ijcd,kdab->abcijk', ('triples_Gamma_28_oovo', 'u_oovv')),
            (-1, 6, 'ijcd,kdba->abcijk', ('triples_Gamma_29_oovo', 'u_oovv')),
            (5, 6, 'idbc,jkad->abcijk', ('triples_Gamma_8_ovvv', 'u_oovv')),
            (-1, 6, 'idbc,jkda->abcijk', ('triples_Gamma_9_ovvv', 'u_oovv')),
        ),
    ),
)


LEFT_AMPLITUDE_PRODUCTS = ((('l3', 't3'), 'acdefg,cdefgb->ab',
  (((((0, 3, 4, 5, 1, 2), 1.0), ((0, 3, 5, 4, 1, 2), -0.2),
     ((0, 4, 3, 5, 1, 2), -0.4), ((0, 4, 5, 3, 1, 2), -0.4)),
    (((3, 4, 5, 1, 2, 0), 1.0),), (('triples_D_1_vv', 'vv', (1, 0), 1.0),)),)),
 (('l3', 't3'), 'acdefg,cdefgb->ab',
  (((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 4, 0, 1, 2, 5), -0.4), ((3, 5, 0, 1, 2, 4), -0.4),
     ((4, 5, 0, 1, 2, 3), 1.0)),
    (('triples_D_2_oo', 'oo', (0, 1), 1.0),)),
   ((((3, 5, 4, 0, 1, 2), 1.0),), (((4, 5, 0, 1, 2, 3), 1.0),),
    (('triples_D_2_oo', 'oo', (0, 1), -0.2),)))),
 (('l3', 't2'), 'abcefg,efgd->abcd',
  (((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), -0.2),
     ((3, 1, 2, 5, 4, 0), -0.2)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_8_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), 1.0),
     ((3, 1, 2, 5, 4, 0), 1.0)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_9_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), -0.2),
     ((3, 1, 0, 4, 5, 2), -0.2), ((3, 1, 0, 5, 4, 2), -0.2),
     ((3, 1, 2, 4, 5, 0), -0.2), ((3, 1, 2, 5, 4, 0), -0.2)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_16_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), 1.0),
     ((3, 1, 0, 4, 5, 2), -5.0), ((3, 1, 0, 5, 4, 2), 1.0),
     ((3, 1, 2, 4, 5, 0), 1.0), ((3, 1, 2, 5, 4, 0), 1.0)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_17_vovv', 'vovv', (3, 0, 1, 2), 1.0),
     ('triples_Gamma_21_ovvv', 'ovvv', (0, 3, 1, 2), 1.0))))),
 (('l3', 't3'), 'abefgh,efghcd->abcd',
  (((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 5, 4), 1.0), ((4, 0, 1, 2, 3, 5), 1.0),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_10_oooo', 'oooo', (0, 1, 2, 3), 1.0),)),
   ((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 5, 4), -0.2), ((4, 0, 1, 2, 3, 5), -0.2),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_11_oooo', 'oooo', (0, 1, 2, 3), 1.0),)),
   ((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 4, 5), -0.2), ((4, 0, 1, 2, 3, 5), -0.2),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_23_oooo', 'oooo', (0, 1, 2, 3), 1.0),)),
   ((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 4, 5), 1.0), ((4, 0, 1, 2, 3, 5), 1.0),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_24_oooo', 'oooo', (0, 1, 2, 3), 1.0),)))),
 (('l3', 't3'), 'abefgh,efghcd->abcd',
  (((((3, 0, 4, 5, 1, 2), 1.0), ((3, 1, 4, 5, 0, 2), 1.0),
     ((3, 1, 5, 4, 0, 2), 1.0)),
    (((3, 4, 1, 2, 5, 0), 1.0),),
    (('triples_Gamma_12_ovov', 'ovov', (0, 3, 2, 1), -0.4),
     ('triples_Gamma_19_vovo', 'vovo', (3, 0, 1, 2), -0.4),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), -0.4),
     ('triples_Gamma_13_ovov', 'ovov', (0, 3, 2, 1), 0.2),
     ('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), 0.2))),
   ((((3, 0, 4, 5, 1, 2), 1.0), ((3, 1, 4, 5, 0, 2), -5.0),
     ((3, 1, 5, 4, 0, 2), 1.0)),
    (((3, 5, 1, 2, 4, 0), 1.0),),
    (('triples_Gamma_12_ovov', 'ovov', (0, 3, 2, 1), -0.4),
     ('triples_Gamma_19_vovo', 'vovo', (3, 0, 1, 2), -0.4),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), -0.4),
     ('triples_Gamma_13_ovov', 'ovov', (0, 3, 2, 1), 0.2),
     ('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), 0.2))),
   ((((3, 0, 4, 5, 1, 2), 1.0), ((3, 0, 5, 4, 1, 2), -0.2),
     ((3, 1, 4, 5, 0, 2), -0.4), ((3, 1, 5, 4, 0, 2), -0.4)),
    (((4, 5, 1, 2, 3, 0), 1.0),),
    (('triples_Gamma_12_ovov', 'ovov', (0, 3, 2, 1), 1.0),
     ('triples_Gamma_19_vovo', 'vovo', (3, 0, 1, 2), 1.0),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), 1.0),
     ('triples_Gamma_13_ovov', 'ovov', (0, 3, 2, 1), 1.0),
     ('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), 1.0))),
   ((((3, 0, 4, 5, 1, 2), 1.0), ((3, 1, 4, 5, 0, 2), -1.0)),
    (((3, 5, 1, 2, 4, 0), 1.0),),
    (('triples_Gamma_13_ovov', 'ovov', (0, 3, 2, 1), -1.2),
     ('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), -1.2))))),
 (('l3', 't2'), 'abcefg,efgd->abcd',
  (((((3, 4, 0, 5, 1, 2), 1.0),), (((2, 0, 1, 3), 1.0), ((3, 0, 1, 2), 1.0)),
    (('triples_Gamma_27_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_28_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), 1.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), -5.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), -5.0),
     ('triples_Gamma_29_oovo', 'oovo', (0, 1, 2, 3), 1.0))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 2, 5, 0, 1), 0.16666666666666666)),
    (((2, 0, 1, 3), 1.0),),
    (('triples_Gamma_28_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -1.2),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 6.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 6.0))),
   ((((3, 4, 2, 5, 0, 1), 1.0),), (((3, 0, 1, 2), 1.0),),
    (('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -0.2),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 1.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 1.0))),
   ((((3, 4, 1, 5, 0, 2), 1.0),), (((2, 0, 1, 3), 1.0), ((3, 0, 1, 2), 1.0)),
    (('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -0.2),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 1.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 1.0))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 1, 5, 0, 2), -1.0)), (((3, 0, 1, 2), 1.0),),
    (('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 6.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 6.0))),
   ((((3, 4, 2, 5, 0, 1), 1.0),), (((2, 0, 1, 3), 1.0),),
    (('triples_Gamma_29_oovo', 'oovo', (0, 1, 2, 3), 1.0),)))),
 (('l3', 't3'), 'abcghi,ghidef->abcdef',
  (((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 2, 5, 0, 1), 1.0)),
    (((3, 1, 2, 4, 5, 0), -0.5), ((4, 1, 2, 5, 3, 0), 1.0),
     ((5, 1, 2, 4, 3, 0), 1.0)),
    (('triples_Gamma3_10_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.0),
     ('triples_Gamma3_11_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.0),
     ('triples_Gamma3_5_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -0.2),
     ('triples_Gamma3_6_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -0.2))),
   ((((3, 4, 1, 5, 0, 2), 1.0),),
    (((3, 1, 2, 4, 5, 0), -0.5), ((4, 1, 2, 5, 3, 0), -0.2),
     ((5, 1, 2, 4, 3, 0), 1.0)),
    (('triples_Gamma3_10_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -5.0),
     ('triples_Gamma3_11_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -5.0),
     ('triples_Gamma3_5_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.0),
     ('triples_Gamma3_6_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.0))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 1, 5, 0, 2), -1.0),
     ((3, 4, 2, 5, 0, 1), 1.0)),
    (((3, 1, 2, 4, 5, 0), 1.0),),
    (('triples_Gamma3_11_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.5),
     ('triples_Gamma3_6_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -0.3))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 1, 5, 0, 2), -1.0)),
    (((3, 1, 2, 4, 5, 0), 1.0), ((5, 1, 2, 4, 3, 0), -2.0)),
    (('triples_Gamma3_5_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), -0.6),)),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 1, 5, 0, 2), -1.0)),
    (((5, 1, 2, 4, 3, 0), 1.0),),
    (('triples_Gamma3_6_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.2),)))))


LEFT_SHARED_DENSITY = (
    'triples_Gamma_20_vvvv',
    (
        (1, 1, 'cdefgh,abefgh->abcd', ('l3', 't3')),
        (-1, 5, 'cdefgh,abefhg->abcd', ('l3', 't3')),
        (-1, 5, 'cdefgh,abegfh->abcd', ('l3', 't3')),
        (-1, 5, 'cdefgh,abeghf->abcd', ('l3', 't3')),
        (-1, 5, 'cdefgh,abehfg->abcd', ('l3', 't3')),
        (-1, 5, 'cdefgh,abehgf->abcd', ('l3', 't3')),
    ),
    (
        (1, (-5, 6, 'bcad,idbc->ai', ('triples_Gamma_20_vvvv', 'u_dressed_ovvv'))),
        (2, (5, 6, 'cdab,ijcd->abij', ('triples_Gamma_20_vvvv', 'u_oovv'))),
    ),
)
