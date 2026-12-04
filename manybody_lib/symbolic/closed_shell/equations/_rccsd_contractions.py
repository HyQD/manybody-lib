"""Contraction tables for the T1-dressed RCCSD residuals and densities.

Each expression entry is (coefficient, "symbol:indices ..."). Tensor
slots are grouped as creation/annihilation. Repeated labels are summed.
The inputs f, u are T1 dressed, and t denotes RCCSD T2 throughout.
"""

from fractions import Fraction

HALF = Fraction(1, 2)

blocks = (
    ("F", "ae", ((1, "f:ae"), (-1, "t:afmn L:mnef"))),
    ("F", "mi", ((1, "f:mi"), (1, "t:efin L:mnef"))),
    ("F", "me", ((1, "f:me"),)),
    ("W", "mnij", ((1, "u:mnij"), (1, "t:efij u:mnef"))),
    (
        "W",
        "mbej",
        ((1, "u:mbej"), (-1, "t:fbjn u:mnef"), (1, "t:bfjn L:mnef")),
    ),
    ("W", "mbje", ((1, "u:mbje"), (-1, "t:fbjn u:mnfe"))),
    (
        "W",
        "abei",
        (
            (1, "u:abei"),
            (-1, "F:me t:abmi"),
            (1, "t:abmn u:mnei"),
            (-1, "t:faim u:mbef"),
            (-1, "t:fbim u:amef"),
            (1, "t:fbmi L:amef"),
        ),
    ),
    (
        "W",
        "mbij",
        (
            (1, "u:mbij"),
            (1, "F:me t:ebij"),
            (1, "t:efij u:mbef"),
            (-1, "t:ebin u:mnej"),
            (-1, "t:ebjn u:mnie"),
            (1, "t:bejn L:mnie"),
        ),
    ),
    (
        "Wr",
        "mbej",
        ((1, "W:mbej"), (HALF, "t:fbjn u:mnef"), (-HALF, "t:bfjn L:mnef")),
    ),
    ("Wr", "mbje", ((-1, "W:mbje"), (-HALF, "t:fbjn u:mnfe"))),
    ("G", "ae", ((-1, "l:ijab t:ebij"),)),
    ("G", "mi", ((1, "t:abmj l:ijab"),)),
    ("C", "klij", ((1, "l:klcd t:cdij"),)),
)

# Add the T1-dressed reference energy separately.
right_energy_correlation = ((1, "t:abij L:ijab"),)

right_singles = (
    (1, "f:ai"),
    (1, "B:aeim F:me"),
    (1, "B:efmi u:maef"),
    (-1, "t:aemn L:nmei"),
)

right_doubles_explicit = (
    (1, "u:abij"),
    # The shared t2.u.t2 contribution of both ladders is in W:mnij.
    (1, "t:abmn W:mnij"),
    (1, "t:efij u:abef"),
)

right_doubles_pair = (
    (1, "t:aeij F:be"),
    (-1, "t:abim F:mj"),
    (1, "B:aeim Wr:mbej"),
    (1, "t:aeim Wr:mbje"),
    (1, "t:aemj Wr:mbie"),
)

left_singles = (
    (2, "F:ia"),
    (1, "l:ie F:ea"),
    (-1, "F:im l:ma"),
    (2, "W:ieam l:me"),
    (-1, "W:iema l:me"),
    (1, "l:imef W:efam"),
    (-1, "W:iemn l:mnae"),
    (-1, "L:eifa G:ef"),
    (-1, "L:mina G:mn"),
)

left_doubles_pair = (
    (1, "L:ijab"),
    (2, "l:ia F:jb"),
    (-1, "l:ja F:ib"),
    (1, "l:ijeb F:ea"),
    (-1, "F:im l:mjab"),
    (HALF, "W:ijmn l:mnab"),
    # Apply the physical VVVV block without constructing its T2 dressing.
    (HALF, "l:ijef u:efab"),
    (HALF, "l:ijef t:efmn u:mnab"),
    (1, "l:ie L:ejab"),
    (-1, "l:mb L:jima"),
    (2, "W:ieam l:mjeb"),
    (-1, "W:iema l:mjeb"),
    (-1, "l:mibe W:jema"),
    (-1, "l:mieb W:jeam"),
    (1, "L:ijeb G:ae"),
    (-1, "G:mi L:mjab"),
)


# Normal-ordered densities after removing T1, with creation-first block keys.
normal_one_body = {
    "ij": ((-1, "G:ij"),),
    "ia": ((1, "l:jb B:abij"),),
    "ai": ((1, "l:ia"),),
    "ab": ((-1, "G:ab"),),
}

normal_two_body = {
    "ijkl": (((1, "C:klij"),), ()),
    "ijak": (((-1, "l:kb B:abij"),), ()),
    "aijk": ((), ()),
    "ijab": (
        (
            (2, "B:abij"),
            (1, "C:klij t:abkl"),
            (1, "l:klcd B:acik B:bdjl"),
            (-2, "l:klcd t:acjk t:bdil"),
            (1, "l:klcd t:aclj t:bdki"),
        ),
        (
            (-1, "G:jk B:abik"),
            (1, "G:cb B:acij"),
            (1, "l:klcd t:acjk t:bdli"),
        ),
    ),
    "abij": (((1, "l:ijab"),), ()),
    "aibj": (
        ((-1, "l:jkac t:bcik"), (-1, "l:jkca t:bcki")),
        (),
    ),
    "iabj": (((1, "l:jkac B:bcik"),), ()),
    "aibc": (((1, "l:ja B:bcji"),), ()),
    "abci": ((), ()),
    "abcd": (((1, "l:ijab t:cdij"),), ()),
}
