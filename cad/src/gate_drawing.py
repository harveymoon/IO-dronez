from cad.eng_drawing import Sheet, eng_drawing

from gate import (BASE, BASE_T, BOARD_BOTTOM, HOLE_D, HOLE_Z, INNER, OPENING_Z, OUTER, POST,
                  POST_LEN, POST_TOP, POST_Y, T, assembly, base, board, post, stand)

COMMON = dict(author="air65", revision="A", revisions=[("A", "2026-12-14", "INITIAL RELEASE")])


@eng_drawing(out="../PDF/air65_gate_drawing.pdf")
def gate_drawing():
    # sheet 1: the gate as it stands
    s1 = Sheet("A3", scale=0.1, title="AIR65 COURSE GATE - ASSEMBLY", part_number="AIR65-GATE-000",
               material="SEE SHEETS 2 AND 3", notes=[
                   "QUANTITY: 4 GATES (4 BOARDS ON 4 STANDS) PLUS 4 SPARE BOARDS.",
                   "THE DRONE FLIES THROUGH FROM THE FRONT. THE POST IS BEHIND THE BOARD.",
                   "OPENING CENTRE 1000 ABOVE THE FLOOR; THE POST MUST NOT SHOW THROUGH THE OPENING.",
                   "BOARD FIXED TO POST WITH 2 X 5 MM COUNTERSUNK SCREWS, HEADS PAINTED FRONT COLOUR.",
                   "BOARD UPRIGHT (VERTICAL) WITHIN 1 DEG; BOARD FLAT WITHIN 2 MM.",
               ], **COMMON)
    a = assembly()
    front = s1.view(a, "front", at=(110, 160))
    right = s1.view(a, "right", at=(235, 160))
    s1.view(a, "iso", at=(360, 185), label="ISOMETRIC")
    front.dim((-OUTER / 2, 0, BOARD_BOTTOM + OUTER), (OUTER / 2, 0, BOARD_BOTTOM + OUTER))
    front.dim((-OUTER / 2, 0, 0), (-OUTER / 2, 0, OPENING_Z), text="<> OPENING CENTRE")
    front.dim((OUTER / 2, 0, 0), (OUTER / 2, 0, BOARD_BOTTOM))
    front.dim((OUTER / 2, 0, BOARD_BOTTOM + OUTER), (OUTER / 2, 0, BOARD_BOTTOM))
    right.dim((0, T + POST_Y - T / 2 + POST / 2, 0), (0, T + POST_Y - T / 2 + POST / 2, POST_TOP))
    right.note("FRONT (FLIGHT SIDE)", (0, 0, OPENING_Z + 150), offset=(25, 20))

    # sheet 2: the board, the part that gets painted
    s2 = Sheet("A3", scale=0.2, title="AIR65 GATE BOARD", part_number="AIR65-GATE-001",
               material="6 MM FOAMED PVC (OR 6 MM MDF)", general_tolerance="ISO 2768-m", notes=[
                   "QTY 8. ALL 8 NEST ON ONE 1220 X 2440 SHEET (2 X 4).",
                   "OUTER AND OPENING CORNERS SHARP AND SQUARE; OPENING CORNER RADIUS 3 MAX.",
                   "FRONT FACE: MATTE FLUORESCENT ORANGE, RAL 2005. NO GLOSS, NO TEXT OR LOGOS.",
                   "BACK FACE AND ALL EDGES: MATTE MID GREY, RAL 7037.",
                   "COUNTERSINKS ON THE FRONT FACE. HOLES ON THE VERTICAL CENTRE LINE.",
                   "KEEP FLAT: NO WARP OVER 2 MM. STORE FLAT.",
               ], **COMMON)
    b = board().moved(__import__("build123d").Location((0, 0, -BOARD_BOTTOM)))
    BORDER_ = (OUTER - INNER) / 2
    fv = s2.view(b, "front", at=(140, 185))
    rv = s2.view(b, "right", at=(230, 185))
    s2.view(b, "iso", at=(345, 200), scale=0.15, label="ISOMETRIC (1:7)")
    fv.overall()
    fv.dim((-INNER / 2, 0, BORDER_), (INNER / 2, 0, BORDER_), offset=20)
    fv.dim((-INNER / 2, 0, BORDER_), (-INNER / 2, 0, OUTER - BORDER_), offset=20)
    fv.dim((-OUTER / 2, 0, OUTER), (-INNER / 2, 0, OUTER), offset=8)
    fv.dim((OUTER / 2, 0, OUTER), (OUTER / 2, 0, OUTER - (OUTER - INNER) / 2), offset=12)
    z0, z1 = (z - BOARD_BOTTOM for z in HOLE_Z)
    fv.note("2X DIA 5.5 THRU, CSK DIA 11 X 90 DEG ON FRONT", (0, 0, z0), offset=(-8, -25))
    fv.dim((0, 0, z0), (0, 0, z1), offset=30, orientation="v")
    fv.dim((0, 0, 0), (0, 0, z0), offset=30, orientation="v")
    rv.dim((0, 0, OUTER), (0, T, OUTER))

    # sheet 3: the stand
    s3 = Sheet("A3", scale=0.1, title="AIR65 GATE STAND", part_number="AIR65-GATE-002",
               material="POST 40X40 TIMBER OR AL TUBE; BASE 18 MM MDF/PLY", general_tolerance="ISO 2768-c", notes=[
                   "QTY 4.",
                   "POST SQUARE TO BASE. FIX FROM UNDERNEATH: 2 X 5 X 60 CSK SCREWS + GLUE.",
                   "BOARD SCREW PILOTS: DRILL THROUGH BOARD HOLES ON ASSEMBLY.",
                   "ALL OVER: MATTE BLACK, RAL 9005.",
                   "ADD WEIGHT UNDER THE BASE IF NEEDED SO IT DOES NOT TIP OVER (NO FIXING TO FLOOR).",
               ], **COMMON)
    st = stand().moved(__import__("build123d").Location((0, -POST_Y, 0)))
    top, sf, sr = s3.three_views(st)
    s3.view(st, "iso", at=(330, 200), scale=0.06, label="ISOMETRIC (1:16)")
    sf.overall()
    top.dim((-POST / 2, -POST / 2, BASE_T), (POST / 2, -POST / 2, BASE_T), offset=-25)
    top.dim((POST / 2, -POST / 2, BASE_T), (POST / 2, POST / 2, BASE_T), offset=-25)
    top.note("POST CENTRED ON BASE", (0, 0, BASE_T + POST_LEN), offset=(30, 10))
    sr.dim((0, BASE / 2, 0), (0, BASE / 2, BASE_T), offset=10)
    return [s1, s2, s3]


if __name__ == "__main__":
    gate_drawing()
