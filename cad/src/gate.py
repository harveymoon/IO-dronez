"""Air65 course gate: a 600 mm square board with a 400 mm square opening on a single-post stand.

Units mm. Frame: x across the board, y the flight direction (the drone approaches from -y and sees
the front face at y = 0), z up from the floor. The opening's centre is OPENING_Z above the floor,
as in courses/oval-4.json (gate centre 1.00 m up) and src/air65/course.py (board-600).
"""

import build123d as bd

# board (must match the course file's board-600 shape)
OUTER = 600.0
INNER = 400.0
T = 6.0
OPENING_Z = 1000.0
BOARD_BOTTOM = OPENING_Z - OUTER / 2          # 700
BORDER = (OUTER - INNER) / 2                  # 100

# fixing holes: two countersunk holes on the centre line of the bottom border, into the post
HOLE_D = 5.5
CSK_D = 11.0
HOLE_Z = (BOARD_BOTTOM + 25.0, BOARD_BOTTOM + 70.0)

# stand
POST = 40.0                                   # square section
BASE = 400.0
BASE_T = 18.0
POST_TOP = OPENING_Z - INNER / 2 - 10.0       # stops 10 mm below the opening: never in view through it
POST_LEN = POST_TOP - BASE_T
POST_Y = T + POST / 2                         # post centre, right behind the board


def board() -> bd.Part:
    b = bd.Box(OUTER, T, OUTER) - bd.Box(INNER, T, INNER)
    b = b.moved(bd.Location((0, T / 2, OPENING_Z)))
    for z in HOLE_Z:
        hole = bd.Cylinder(HOLE_D / 2, T, rotation=(90, 0, 0)).moved(bd.Location((0, T / 2, z)))
        h = (CSK_D - HOLE_D) / 2
        csk = bd.Cone(CSK_D / 2, HOLE_D / 2, h, rotation=(-90, 0, 0)).moved(bd.Location((0, h / 2, z)))
        b = b - hole - csk
    return b


def post() -> bd.Part:
    return bd.Box(POST, POST, POST_LEN).moved(bd.Location((0, POST_Y, BASE_T + POST_LEN / 2)))


def base() -> bd.Part:
    return bd.Box(BASE, BASE, BASE_T).moved(bd.Location((0, POST_Y, BASE_T / 2)))


def stand() -> bd.Part:
    return post() + base()


def assembly() -> bd.Part:
    return board() + stand()
