# 魔方合法性校验器

FACES = ["U", "R", "F", "D", "L", "B"]
COLORS = ["U", "R", "F", "D", "L", "B"]

# 标准魔方角块 (顺时针顺序排列三个面)
# 这里以 U 为顶，F 为前。
# 角块位置: URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB
CORNER_POSITIONS = [
    ("U", "R", "F"), ("U", "F", "L"), ("U", "L", "B"), ("U", "B", "R"),
    ("D", "F", "R"), ("D", "L", "F"), ("D", "B", "L"), ("D", "R", "B")
]

# 标准魔方棱块
EDGE_POSITIONS = [
    ("U", "R"), ("U", "F"), ("U", "L"), ("U", "B"),
    ("D", "R"), ("D", "F"), ("D", "L"), ("D", "B"),
    ("F", "R"), ("F", "L"), ("B", "L"), ("B", "R")
]

def generate_valid_pieces():
    valid_corners = set()
    for c in CORNER_POSITIONS:
        p1, p2, p3 = c
        valid_corners.add("".join(sorted([p1, p2, p3])))
        
    valid_edges = set()
    for e in EDGE_POSITIONS:
        p1, p2 = e
        valid_edges.add("".join(sorted([p1, p2])))
        
    return valid_corners, valid_edges

VALID_CORNERS, VALID_EDGES = generate_valid_pieces()

def check_counts(state):
    """
    state: list of 54 string labels (or dicts).
    """
    if len(state) != 54:
        return False
    counts = {c: 0 for c in COLORS}
    for label in state:
        if label not in counts:
            return False
        counts[label] += 1
    for c, count in counts.items():
        if count != 9:
            return False
    return True

def extract_pieces(state):
    """
    Extracts corners and edges from a 54-element state string.
    State convention (Kociemba): U1..U9, R1..R9, F1..F9, D1..D9, L1..L9, B1..B9
    1 2 3
    4 5 6
    7 8 9
    """
    # Mapping face name to index offset
    face_offsets = {"U": 0, "R": 9, "F": 18, "D": 27, "L": 36, "B": 45}
    
    def get_color(f, idx):
        return state[face_offsets[f] + idx]
        
    corners = [
        [get_color("U", 8), get_color("R", 0), get_color("F", 2)], # URF
        [get_color("U", 6), get_color("F", 0), get_color("L", 2)], # UFL
        [get_color("U", 0), get_color("L", 0), get_color("B", 2)], # ULB
        [get_color("U", 2), get_color("B", 0), get_color("R", 2)], # UBR
        [get_color("D", 2), get_color("F", 8), get_color("R", 6)], # DFR
        [get_color("D", 0), get_color("L", 8), get_color("F", 6)], # DLF
        [get_color("D", 6), get_color("B", 8), get_color("L", 6)], # DBL
        [get_color("D", 8), get_color("R", 8), get_color("B", 6)]  # DRB
    ]
    
    edges = [
        [get_color("U", 5), get_color("R", 1)], # UR
        [get_color("U", 7), get_color("F", 1)], # UF
        [get_color("U", 3), get_color("L", 1)], # UL
        [get_color("U", 1), get_color("B", 1)], # UB
        [get_color("D", 5), get_color("R", 7)], # DR
        [get_color("D", 1), get_color("F", 7)], # DF
        [get_color("D", 3), get_color("L", 7)], # DL
        [get_color("D", 7), get_color("B", 7)], # DB
        [get_color("F", 5), get_color("R", 3)], # FR
        [get_color("F", 3), get_color("L", 5)], # FL
        [get_color("B", 5), get_color("L", 3)], # BL
        [get_color("B", 3), get_color("R", 5)]  # BR
    ]
    
    return corners, edges

def check_physical_validity(state):
    """
    Check if the pieces in the state physically exist on a Rubik's cube.
    """
    corners, edges = extract_pieces(state)
    
    # Check corners
    seen_corners = set()
    for c in corners:
        if "unknown" in c:
            continue
        c_str = "".join(sorted(c))
        if c_str not in VALID_CORNERS:
            return False
        if c_str in seen_corners:
            return False
        seen_corners.add(c_str)
        
    # Check edges
    seen_edges = set()
    for e in edges:
        if "unknown" in e:
            continue
        e_str = "".join(sorted(e))
        if e_str not in VALID_EDGES:
            return False
        if e_str in seen_edges:
            return False
        seen_edges.add(e_str)
        
    return True
