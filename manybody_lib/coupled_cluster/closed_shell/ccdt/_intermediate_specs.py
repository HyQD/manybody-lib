"""Generated original-integral RCCDT intermediate and residual contractions.

Regenerate with symbolic_derivations/closed_shell/generate_rccsdt_optimized_contractions.py --method ccdt.
"""


RIGHT_INTERMEDIATES = (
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
        'W_ovvo', 'ovvo', (
            (1, 1, 'maec,bcja->mbej', ('L_oovv', 't2')),
            (-1, 1, 'bacj,mcea->mbej', ('t2', 'u_oovv')),
            (1, 1, 'mbej->mbej', ('u_ovvo',)),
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
        'W_ovov', 'ovov', (
            (-1, 1, 'bacj,mcae->mbje', ('t2', 'u_oovv')),
            (1, 1, 'mbje->mbje', ('u_ovov',)),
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
            (1, 1, 'ijka->ijka', ('u_ooov',)),
            (-1, 2, 'ijak->ijka', ('u_oovo',)),
        ),
    ),
    (
        'triples_W_3_vovv', 'vovv', (
            (1, 1, 'iabc->aibc', ('u_ovvv',)),
            (-2, 1, 'iacb->aibc', ('u_ovvv',)),
        ),
    ),
    (
        'W_oooo', 'oooo', (
            (1, 1, 'abij,mnab->mnij', ('t2', 'u_oovv')),
            (1, 1, 'mnij->mnij', ('u_oooo',)),
        ),
    ),
    (
        'triples_F_1_oo', 'oo', (
            (1, 1, 'ij->ij', ('f_oo',)),
            (2, 1, 'abjc,icab->ij', ('t2', 'u_oovv')),
            (-1, 1, 'abjc,icba->ij', ('t2', 'u_oovv')),
        ),
    ),
    (
        'triples_W_6_oooo', 'oooo', (
            (1, 1, 'abkl,ijab->ijkl', ('t2', 'u_oovv')),
            (-1, 5, 'abkl,ijba->ijkl', ('t2', 'u_oovv')),
            (1, 1, 'ijkl->ijkl', ('u_oooo',)),
            (-1, 5, 'ijlk->ijkl', ('u_oooo',)),
        ),
    ),
    (
        'triples_F_2_vv', 'vv', (
            (1, 1, 'ab->ab', ('f_vv',)),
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
            (-1, 4, 'iajb->aijb', ('u_ovov',)),
            (1, 2, 'iabj->aijb', ('u_ovvo',)),
        ),
    ),
    (
        'triples_W_7_vooo', 'vooo', (
            (1, 1, 'ib,abjk->aijk', ('f_ov', 't2')),
            (-5, 1, 'ib,abkj->aijk', ('f_ov', 't2')),
            (2, 1, 'abjc,ickb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abjc,icbk->aijk', ('t2', 'u_oovo')),
            (-10, 1, 'abkc,icjb->aijk', ('t2', 'u_ooov')),
            (5, 1, 'abkc,icbj->aijk', ('t2', 'u_oovo')),
            (-1, 1, 'abcj,ickb->aijk', ('t2', 'u_ooov')),
            (5, 1, 'abcj,icbk->aijk', ('t2', 'u_oovo')),
            (5, 1, 'abck,icjb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abck,icbj->aijk', ('t2', 'u_oovo')),
            (-5, 1, 'bcjk,iabc->aijk', ('t2', 'u_ovvv')),
            (1, 1, 'bcjk,iacb->aijk', ('t2', 'u_ovvv')),
            (-5, 1, 'iajk->aijk', ('u_ovoo',)),
            (1, 1, 'iakj->aijk', ('u_ovoo',)),
        ),
    ),
    (
        'triples_W_8_vooo', 'vooo', (
            (1, 1, 'ib,abjk->aijk', ('f_ov', 't2')),
            (1, 1, 'ib,abkj->aijk', ('f_ov', 't2')),
            (2, 1, 'abjc,ickb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abjc,icbk->aijk', ('t2', 'u_oovo')),
            (2, 1, 'abkc,icjb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abkc,icbj->aijk', ('t2', 'u_oovo')),
            (-1, 1, 'abcj,ickb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abcj,icbk->aijk', ('t2', 'u_oovo')),
            (-1, 1, 'abck,icjb->aijk', ('t2', 'u_ooov')),
            (-1, 1, 'abck,icbj->aijk', ('t2', 'u_oovo')),
            (1, 1, 'bcjk,iabc->aijk', ('t2', 'u_ovvv')),
            (1, 1, 'bcjk,iacb->aijk', ('t2', 'u_ovvv')),
            (1, 1, 'iajk->aijk', ('u_ovoo',)),
            (1, 1, 'iakj->aijk', ('u_ovoo',)),
        ),
    ),
    (
        'triples_W3_4_vooooo', 'vooooo', (
            (1, 1, 'abkl,ijmb->aijklm', ('t2', 'u_ooov')),
            (1, 1, 'abkl,ijbm->aijklm', ('t2', 'u_oovo')),
            (1, 1, 'abkm,ijlb->aijklm', ('t2', 'u_ooov')),
            (1, 1, 'abkm,ijbl->aijklm', ('t2', 'u_oovo')),
            (1, 1, 'abmk,ijlb->aijklm', ('t2', 'u_ooov')),
            (-5, 1, 'abmk,ijbl->aijklm', ('t2', 'u_oovo')),
        ),
    ),
    (
        'triples_W_10_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_ovvv')),
            (-5, 1, 'adei,ebcd->abic', ('t2', 'u_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_ovvv')),
            (-5, 1, 'bdie,eacd->abic', ('t2', 'u_ovvv')),
            (10, 1, 'bdie,eadc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_ovvv')),
            (-5, 1, 'bdei,eadc->abic', ('t2', 'u_ovvv')),
            (-1, 1, 'abic->abic', ('u_vvov',)),
            (5, 1, 'abci->abic', ('u_vvvo',)),
        ),
    ),
    (
        'triples_W3_8_vvooov', 'vvooov', (
            (1, 1, 'adkj,ibcd->abijkc', ('t2', 'u_ovvv')),
            (-1, 2, 'adkj,ibdc->abijkc', ('t2', 'u_ovvv')),
        ),
    ),
    (
        'triples_W_13_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'adei,ebcd->abic', ('t2', 'u_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdei,eadc->abic', ('t2', 'u_ovvv')),
            (-1, 1, 'abic->abic', ('u_vvov',)),
            (-1, 1, 'abci->abic', ('u_vvvo',)),
        ),
    ),
    (
        'triples_W_14_vvov', 'vvov', (
            (1, 1, 'adie,ebcd->abic', ('t2', 'u_ovvv')),
            (-2, 1, 'adie,ebdc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'adei,ebcd->abic', ('t2', 'u_ovvv')),
            (1, 1, 'adei,ebdc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdie,eacd->abic', ('t2', 'u_ovvv')),
            (-2, 1, 'bdie,eadc->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdei,eacd->abic', ('t2', 'u_ovvv')),
            (1, 1, 'bdei,eadc->abic', ('t2', 'u_ovvv')),
            (-1, 1, 'abic->abic', ('u_vvov',)),
            (-1, 1, 'abci->abic', ('u_vvvo',)),
        ),
    ),
    (
        'triples_W_18_oooo', 'oooo', (
            (1, 1, 'ijkl->ijkl', ('u_oooo',)),
            (1, 1, 'ijlk->ijkl', ('u_oooo',)),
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
            (1, 1, 'iajb->aijb', ('u_ovov',)),
            (-2, 1, 'iabj->aijb', ('u_ovvo',)),
        ),
    ),
    (
        'triples_W_20_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_ovov',)),
            (-5, 1, 'iabj->aijb', ('u_ovvo',)),
        ),
    ),
    (
        'triples_W_21_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_ovov',)),
            (-1, 5, 'iabj->aijb', ('u_ovvo',)),
        ),
    ),
    (
        'triples_W_22_voov', 'voov', (
            (1, 1, 'iajb->aijb', ('u_ovov',)),
            (1, 1, 'iabj->aijb', ('u_ovvo',)),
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


RIGHT_DOUBLES_PAIR = (
    (1, 1, 'acid,dbcj->abij', ('B_vvoo', 'Wr_ovvo')),
    (-1, 1, 'ci,abcj->abij', ('F_oo', 't2')),
    (1, 1, 'ac,bcji->abij', ('F_vv', 't2')),
    (1, 1, 'caid,bdjc->abij', ('Wr_ovov', 't2')),
    (1, 1, 'cajd,bdci->abij', ('Wr_ovov', 't2')),
    (-1, 1, 'cd,abdicj->abij', ('f_ov', 't3')),
    (-2, 1, 'abcide,dejc->abij', ('t3', 'triples_W_2_ooov')),
    (1, 1, 'abcdei,decj->abij', ('t3', 'u_oovo')),
    (-1, 1, 'acdije,becd->abij', ('t3', 'triples_W_3_vovv')),
    (-1, 1, 'acdeij,ebcd->abij', ('t3', 'u_ovvv')),
)


RIGHT_DOUBLES = (
    (1, 1, 'cdij,abcd->abij', ('W_oooo', 't2')),
    (2, 1, 'cd,abdijc->abij', ('f_ov', 't3')),
    (1, 1, 'cdij,abcd->abij', ('t2', 'u_vvvv')),
    (1, 1, 'abij->abij', ('u_vvoo',)),
)


RIGHT_TRIPLES = (

)


RIGHT_TRIPLES_GROUPS = (
    (
        ((2, 1, 0, 5, 4, 3), (0, 2, 1, 3, 5, 4)), (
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
    (
        'triples_D_1_vv', 'vv', (

        ),
    ),
    (
        'triples_D_2_oo', 'oo', (

        ),
    ),
    (
        'triples_Gamma_15_oovo', 'oovo', (

        ),
    ),
    (
        'triples_Gamma_16_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_Gamma_18_ovvo', 'ovvo', (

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
        'triples_Gamma_17_vovv', 'vovv', (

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
        'triples_Gamma_6_ooov', 'ooov', (

        ),
    ),
    (
        'triples_Gamma_7_ooov', 'ooov', (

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
    (
        'triples_Gamma_8_ovvv', 'ovvv', (

        ),
    ),
    (
        'triples_Gamma_9_ovvv', 'ovvv', (

        ),
    ),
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
    (-1, 6, 'acdije,cdeb->abij', ('l3', 'u_vvov')),
    (5, 6, 'acdije,cdbe->abij', ('l3', 'u_vvvo')),
    (-1, 6, 'bcdije,cdea->abij', ('l3', 'u_vvov')),
    (-1, 6, 'bcdije,cdae->abij', ('l3', 'u_vvvo')),
    (-1, 6, 'cdaije,cdeb->abij', ('l3', 'u_vvov')),
    (-1, 6, 'cdaije,cdbe->abij', ('l3', 'u_vvvo')),
    (-5, 6, 'abcide,jcde->abij', ('l3', 'u_ovoo')),
    (1, 6, 'abcide,jced->abij', ('l3', 'u_ovoo')),
    (1, 6, 'bacide,jcde->abij', ('l3', 'u_ovoo')),
    (1, 6, 'bacide,jced->abij', ('l3', 'u_ovoo')),
    (1, 6, 'cabide,jcde->abij', ('l3', 'u_ovoo')),
    (1, 6, 'cabide,jced->abij', ('l3', 'u_ovoo')),
    (5, 12, 'ca,ijbc->abij', ('triples_D_1_vv', 'u_oovv')),
    (-5, 6, 'ca,ijcb->abij', ('triples_D_1_vv', 'u_oovv')),
    (5, 12, 'ic,jcab->abij', ('triples_D_2_oo', 'u_oovv')),
    (-5, 6, 'ic,jcba->abij', ('triples_D_2_oo', 'u_oovv')),
    (5, 6, 'icad,jdcb->abij', ('triples_Gamma_15_oovo', 'u_ooov')),
    (-5, 3, 'icad,jdbc->abij', ('triples_Gamma_15_oovo', 'u_oovo')),
    (5, 6, 'icbd,jdac->abij', ('triples_Gamma_15_oovo', 'u_oovo')),
    (5, 3, 'icad,jdbc->abij', ('triples_Gamma_16_ovvv', 'u_ovvv')),
    (-5, 6, 'icad,jdcb->abij', ('triples_Gamma_16_ovvv', 'u_ovvv')),
    (-5, 6, 'icbd,jdac->abij', ('triples_Gamma_16_ovvv', 'u_ovvv')),
    (5, 3, 'icad,jdbc->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (-5, 6, 'icad,jdcb->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (-5, 6, 'icbd,jdac->abij', ('triples_Gamma_18_ovvo', 'u_oovv')),
    (1, 6, 'icbd,jdca->abij', ('triples_Gamma_21_ovvv', 'u_ovvv')),
    (-1, 6, 'icbd,jdca->abij', ('triples_Gamma_22_oovo', 'u_ooov')),
    (5, 12, 'icbd,jdca->abij', ('triples_Gamma_25_ovvo', 'u_oovv')),
)


LEFT_DOUBLES = (
    (2, 1, 'ijab->abij', ('L_oovv',)),
    (1, 6, 'ic,jcab->abij', ('f_ov', 'triples_Gamma_21_ovvv')),
    (-5, 6, 'jc,icab->abij', ('f_ov', 'triples_Gamma_16_ovvv')),
    (1, 6, 'ca,ijbc->abij', ('f_ov', 'triples_Gamma_22_oovo')),
    (-5, 6, 'cb,ijac->abij', ('f_ov', 'triples_Gamma_15_oovo')),
    (1, 1, 'cdij,cdef,efab->abij', ('l2', 't2', 'u_oovv')),
    (1, 1, 'cdij,cdab->abij', ('l2', 'u_vvvv')),
    (-5, 6, 'abcide,fgde,jcfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'abcide,fgde,jcgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'abcide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 3, 'abcide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'abcide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'abcide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'bacide,fgde,jcfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'bacide,fgde,jcgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'bacide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'bacide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'cabide,fgde,jcfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'cabide,fgde,jcgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'cabide,cfgdeh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfgdeh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'cabide,cfgedh,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfgedh,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfghde,jhfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabide,cfghde,jhgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'abcjde,fgde,icfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'abcjde,fgde,icgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'abcjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'abcjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'abcjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 6, 'bacjde,fgde,icfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'bacjde,fgde,icgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'bacjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-5, 3, 'bacjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'bacjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (5, 6, 'bacjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'bacjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 6, 'cabjde,fgde,icfg->abij', ('l3', 't2', 'u_ovvv')),
    (1, 6, 'cabjde,fgde,icgf->abij', ('l3', 't2', 'u_ovvv')),
    (1, 3, 'cabjde,cfgdeh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfgdeh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (1, 3, 'cabjde,cfgedh,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfgedh,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfghde,ihfg->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'cabjde,cfghde,ihgf->abij', ('l3', 't3', 'u_oovv')),
    (-1, 6, 'ijcade,decb->abij', ('triples_Gamma3_1_ooovoo', 'u_ooov')),
    (-1, 6, 'ijcbde,deca->abij', ('triples_Gamma3_1_ooovoo', 'u_ooov')),
    (1, 3, 'ijcbde,deac->abij', ('triples_Gamma3_10_oovvoo', 'u_oovv')),
    (-1, 6, 'ijcbde,deca->abij', ('triples_Gamma3_11_oovvoo', 'u_oovv')),
    (-5, 3, 'icdabe,jecd->abij', ('triples_Gamma3_12_oovvvo', 'u_ooov')),
    (5, 6, 'icdabe,jecd->abij', ('triples_Gamma3_13_ovovvo', 'u_oovo')),
    (1, 3, 'jcdabe,iecd->abij', ('triples_Gamma3_16_oovvvo', 'u_ooov')),
    (-1, 6, 'jcdabe,iecd->abij', ('triples_Gamma3_17_ovovvo', 'u_oovo')),
    (5, 6, 'ijcade,debc->abij', ('triples_Gamma3_2_ooovoo', 'u_oovo')),
    (-5, 6, 'ijcade,debc->abij', ('triples_Gamma3_3_oovvov', 'u_ovvv')),
    (5, 3, 'ijcade,decb->abij', ('triples_Gamma3_4_oovvov', 'u_ovvv')),
    (-5, 3, 'ijcade,debc->abij', ('triples_Gamma3_5_oovvoo', 'u_oovv')),
    (5, 6, 'ijcade,decb->abij', ('triples_Gamma3_6_oovvoo', 'u_oovv')),
    (-1, 6, 'ijcbde,deac->abij', ('triples_Gamma3_7_ooovoo', 'u_oovo')),
    (1, 6, 'ijcbde,deac->abij', ('triples_Gamma3_8_oovvov', 'u_ovvv')),
    (-1, 3, 'ijcbde,deca->abij', ('triples_Gamma3_9_oovvov', 'u_ovvv')),
    (5, 6, 'cdab,ijcd->abij', ('triples_Gamma_16_ovvv', 'u_ooov')),
    (-1, 6, 'cdab,ijcd->abij', ('triples_Gamma_17_vovv', 'u_oovo')),
    (5, 6, 'ijcd,cdab->abij', ('triples_Gamma_23_oooo', 'u_oovv')),
    (-1, 6, 'ijcd,cdba->abij', ('triples_Gamma_24_oooo', 'u_oovv')),
    (-5, 6, 'ijcd,cdba->abij', ('triples_Gamma_6_ooov', 'u_ovvv')),
    (1, 6, 'ijcd,cdab->abij', ('triples_Gamma_7_ooov', 'u_ovvv')),
)


LEFT_TRIPLES = (

)


LEFT_TRIPLES_GROUPS = (
    (
        ((2, 1, 0, 5, 4, 3), (0, 2, 1, 3, 5, 4)), (
            (-5, 6, 'kd,abcijd->abcijk', ('f_oo', 'l3')),
            (1, 6, 'kd,bacijd->abcijk', ('f_oo', 'l3')),
            (2, 1, 'kc,abij->abcijk', ('f_ov', 'l2')),
            (5, 6, 'dc,abdijk->abcijk', ('f_vv', 'l3')),
            (-1, 6, 'dc,badijk->abcijk', ('f_vv', 'l3')),
            (-5, 3, 'abdijk,defg,fgce->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'abdijk,defg,fgec->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 3, 'badijk,defg,fgce->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'badijk,defg,fgec->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'decijk,deab->abcijk', ('l3', 'u_vvvv')),
            (-1, 6, 'decijk,deba->abcijk', ('l3', 'u_vvvv')),
            (-5, 3, 'abcijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'abcijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (-5, 6, 'abdije,kdec->abcijk', ('l3', 'u_ovov')),
            (5, 3, 'abdije,kdce->abcijk', ('l3', 'u_ovvo')),
            (1, 3, 'bacijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'badije,kdec->abcijk', ('l3', 'u_ovov')),
            (-1, 3, 'badije,kdce->abcijk', ('l3', 'u_ovvo')),
            (5, 6, 'cabkde,fgde,ijfg->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'cabkde,fgde,ijgf->abcijk', ('l3', 't2', 'u_oovv')),
            (5, 6, 'cabkde,ijde->abcijk', ('l3', 'u_oooo')),
            (-1, 6, 'cabkde,ijed->abcijk', ('l3', 'u_oooo')),
            (5, 6, 'ijkcde,deab->abcijk', ('triples_Gamma3_20_ooovoo', 'u_oovv')),
            (-1, 6, 'ijkcde,deba->abcijk', ('triples_Gamma3_20_ooovoo', 'u_oovv')),
            (10, 3, 'ijdabe,kecd->abcijk', ('triples_Gamma3_21_oovvvo', 'u_oovv')),
            (-5, 3, 'ijdabe,kedc->abcijk', ('triples_Gamma3_21_oovvvo', 'u_oovv')),
        ),
    ),
    (
        ((0, 2, 1, 3, 5, 4), (1, 0, 2, 4, 3, 5), (2, 0, 1, 5, 3, 4), (1, 2, 0, 4, 5, 3), (2, 1, 0, 5, 4, 3)), (
            (1, 6, 'id,abcjkd->abcijk', ('f_oo', 'l3')),
            (1, 6, 'id,acbjkd->abcijk', ('f_oo', 'l3')),
            (-1, 1, 'ib,acjk->abcijk', ('f_ov', 'l2')),
            (-1, 6, 'da,bcdijk->abcijk', ('f_vv', 'l3')),
            (-1, 6, 'da,bdcijk->abcijk', ('f_vv', 'l3')),
            (-1, 1, 'adij,kdbc->abcijk', ('l2', 'u_ovvv')),
            (2, 1, 'adij,kdcb->abcijk', ('l2', 'u_ovvv')),
            (-1, 1, 'cdij,kdab->abcijk', ('l2', 'u_ovvv')),
            (-2, 1, 'abid,jkdc->abcijk', ('l2', 'u_ooov')),
            (1, 1, 'abid,jkcd->abcijk', ('l2', 'u_oovo')),
            (1, 1, 'bcid,jkad->abcijk', ('l2', 'u_oovo')),
            (1, 3, 'acdijk,defg,fgbe->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'acdijk,defg,fgeb->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 3, 'bcdijk,defg,fgae->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bcdijk,defg,fgea->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bdeijk,deac->abcijk', ('l3', 'u_vvvv')),
            (-1, 6, 'bdeijk,deca->abcijk', ('l3', 'u_vvvv')),
            (1, 3, 'acbijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'acbijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'acdije,kdeb->abcijk', ('l3', 'u_ovov')),
            (-5, 6, 'acdije,kdbe->abcijk', ('l3', 'u_ovvo')),
            (1, 6, 'adbije,kdec->abcijk', ('l3', 'u_ovov')),
            (-1, 3, 'adbije,kdce->abcijk', ('l3', 'u_ovvo')),
            (-5, 6, 'adcije,kdeb->abcijk', ('l3', 'u_ovov')),
            (1, 6, 'adcije,kdbe->abcijk', ('l3', 'u_ovvo')),
            (1, 3, 'bcaijd,efdg,kgef->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bcaijd,efdg,kgfe->abcijk', ('l3', 't2', 'u_oovv')),
            (1, 6, 'bcdije,kdea->abcijk', ('l3', 'u_ovov')),
            (1, 6, 'bcdije,kdae->abcijk', ('l3', 'u_ovvo')),
            (1, 6, 'bdaije,kdec->abcijk', ('l3', 'u_ovov')),
            (-1, 3, 'bdaije,kdce->abcijk', ('l3', 'u_ovvo')),
            (1, 6, 'bdcije,kdea->abcijk', ('l3', 'u_ovov')),
            (1, 6, 'bdcije,kdae->abcijk', ('l3', 'u_ovvo')),
            (1, 6, 'cdaije,kdeb->abcijk', ('l3', 'u_ovov')),
            (1, 6, 'cdaije,kdbe->abcijk', ('l3', 'u_ovvo')),
            (1, 6, 'cdbije,kdea->abcijk', ('l3', 'u_ovov')),
            (1, 6, 'cdbije,kdae->abcijk', ('l3', 'u_ovvo')),
            (-1, 6, 'bacide,fgde,jkfg->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacide,fgde,jkgf->abcijk', ('l3', 't2', 'u_oovv')),
            (-1, 6, 'bacide,jkde->abcijk', ('l3', 'u_oooo')),
            (-1, 6, 'bacide,jked->abcijk', ('l3', 'u_oooo')),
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
  (((((3, 4, 0, 5, 1, 2), 1.0),), (((2, 0, 1, 3), 1.0), ((3, 0, 1, 2), 1.0)),
    (('triples_Gamma_27_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_28_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), 1.0),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), -5.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), -5.0),
     ('triples_Gamma_29_oovo', 'oovo', (0, 1, 2, 3), 1.0))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 2, 5, 0, 1), 0.16666666666666666)),
    (((2, 0, 1, 3), 1.0),),
    (('triples_Gamma_28_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -1.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -1.2),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 6.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 6.0))),
   ((((3, 4, 2, 5, 0, 1), 1.0),), (((3, 0, 1, 2), 1.0),),
    (('triples_Gamma_26_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -0.2),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 1.0))),
   ((((3, 4, 1, 5, 0, 2), 1.0),), (((2, 0, 1, 3), 1.0), ((3, 0, 1, 2), 1.0)),
    (('triples_Gamma_15_oovo', 'oovo', (0, 1, 2, 3), -0.2),
     ('triples_Gamma_6_ooov', 'ooov', (0, 1, 3, 2), -0.2),
     ('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 1.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 1.0))),
   ((((3, 4, 0, 5, 1, 2), 1.0), ((3, 4, 1, 5, 0, 2), -1.0)), (((3, 0, 1, 2), 1.0),),
    (('triples_Gamma_22_oovo', 'oovo', (0, 1, 2, 3), 6.0),
     ('triples_Gamma_7_ooov', 'ooov', (0, 1, 3, 2), 6.0))),
   ((((3, 4, 2, 5, 0, 1), 1.0),), (((2, 0, 1, 3), 1.0),),
    (('triples_Gamma_29_oovo', 'oovo', (0, 1, 2, 3), 1.0),)))),
 (('l3', 't2'), 'abcefg,efgd->abcd',
  (((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), -0.2),
     ((3, 1, 0, 4, 5, 2), -0.2), ((3, 1, 0, 5, 4, 2), -0.2),
     ((3, 1, 2, 4, 5, 0), -0.2), ((3, 1, 2, 5, 4, 0), -0.2)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_16_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), 1.0),
     ((3, 1, 0, 4, 5, 2), -5.0), ((3, 1, 0, 5, 4, 2), 1.0),
     ((3, 1, 2, 4, 5, 0), 1.0), ((3, 1, 2, 5, 4, 0), 1.0)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_21_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),
     ('triples_Gamma_17_vovv', 'vovv', (3, 0, 1, 2), 1.0))),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), -0.2),
     ((3, 1, 2, 5, 4, 0), -0.2)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_8_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)),
   ((((3, 0, 1, 4, 5, 2), 1.0), ((3, 0, 1, 5, 4, 2), 1.0),
     ((3, 1, 2, 5, 4, 0), 1.0)),
    (((2, 3, 1, 0), 1.0),),
    (('triples_Gamma_9_ovvv', 'ovvv', (0, 3, 1, 2), 1.0),)))),
 (('l3', 't3'), 'abefgh,efghcd->abcd',
  (((((3, 0, 4, 5, 1, 2), 1.0),),
    (((3, 4, 1, 2, 5, 0), 0.2), ((3, 5, 1, 2, 4, 0), -1.0),
     ((4, 5, 1, 2, 3, 0), 1.0)),
    (('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), 1.0),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), -2.0))),
   ((((3, 0, 5, 4, 1, 2), 1.0),), (((4, 5, 1, 2, 3, 0), 1.0),),
    (('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), -0.2),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), 0.4))),
   ((((3, 1, 4, 5, 0, 2), 1.0), ((3, 1, 5, 4, 0, 2), 1.0)),
    (((3, 4, 1, 2, 5, 0), -0.5), ((3, 5, 1, 2, 4, 0), -0.5),
     ((4, 5, 1, 2, 3, 0), 1.0)),
    (('triples_Gamma_18_ovvo', 'ovvo', (0, 3, 1, 2), -0.4),
     ('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), 0.8))),
   ((((3, 0, 4, 5, 1, 2), 1.0), ((3, 1, 4, 5, 0, 2), -1.0)),
    (((3, 5, 1, 2, 4, 0), 1.0),),
    (('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), -2.4),)),
   ((((3, 0, 4, 5, 1, 2), 1.0), ((3, 0, 5, 4, 1, 2), -0.2),
     ((3, 1, 4, 5, 0, 2), -0.4), ((3, 1, 5, 4, 0, 2), -0.4)),
    (((4, 5, 1, 2, 3, 0), 1.0),),
    (('triples_Gamma_25_ovvo', 'ovvo', (0, 3, 1, 2), 3.0),)))),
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
    (('triples_Gamma3_6_oovvoo', 'oovvoo', (0, 1, 5, 2, 3, 4), 1.2),)))),
 (('l3', 't3'), 'abefgh,efghcd->abcd',
  (((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 4, 5), -0.2), ((4, 0, 1, 2, 3, 5), -0.2),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_23_oooo', 'oooo', (0, 1, 2, 3), 1.0),)),
   ((((3, 4, 5, 0, 1, 2), 1.0),),
    (((3, 0, 1, 2, 4, 5), 1.0), ((4, 0, 1, 2, 3, 5), 1.0),
     ((5, 0, 1, 2, 3, 4), 1.0)),
    (('triples_Gamma_24_oooo', 'oooo', (0, 1, 2, 3), 1.0),)))))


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
        (2, (5, 6, 'cdab,ijcd->abij', ('triples_Gamma_20_vvvv', 'u_oovv'))),
    ),
)
