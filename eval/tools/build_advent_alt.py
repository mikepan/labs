"""Build AoC-Alt: original anti-memorization variants of the AoC puzzles."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import random
import re
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_DIR = REPO_ROOT / "eval" / "tests" / "test5-alt"
TEST_NAME = "AoC-Alt"

sys.path.insert(0, str(REPO_ROOT))

from eval.tools import build_advent as base


@dataclass
class AltPuzzle:
    year: int
    day: int
    title: str
    prompt: str
    generate: object
    solve: object
    examples: list[tuple] = field(default_factory=list)
    kind: str = "int"

    @property
    def key(self) -> str:
        return f"{self.year}-{self.day:02d}"


PUZZLES: list[AltPuzzle] = []


def alt(year: int, day: int, title: str, prompt: str, examples: list[tuple], kind: str = "int"):
    def wrap(generate):
        PUZZLES.append(AltPuzzle(year, day, title, prompt, generate, None, examples, kind))
        return generate

    return wrap


def resolve_generators() -> None:
    for puzzle in PUZZLES:
        if puzzle.generate is None:
            puzzle.generate = globals()[f"gen_alt_{puzzle.year}_{puzzle.day:02d}"]
        if puzzle.solve is None:
            puzzle.solve = globals()[f"solve_alt_{puzzle.year}_{puzzle.day:02d}"]


def _answer_text(kind: str, answer: str) -> str:
    if kind == "int":
        return str(int(answer))
    if kind == "coords":
        x, y = answer.split(",")
        return f"{int(x)},{int(y)}"
    return answer.strip().lower()


def _prompt(body: str) -> str:
    instruction = (
        "The input is in `input.txt`. Write ONLY the final answer to `answer.txt`. "
        "No explanations, labels, or extra output."
    )
    return f"{body.strip()}\n\n{instruction}"


def _answer_in_prompt(kind: str, answer: str, prompt: str) -> bool:
    if kind == "int":
        return str(int(answer)) in re.findall(r"-?\d+", prompt)
    if kind == "coords":
        return answer.replace(" ", "") in prompt.replace(" ", "")
    return answer.strip().lower() in re.findall(r"[A-Za-z]+", prompt.lower())


# ==============================================================================
# 2025
# ==============================================================================

@alt(
    2025, 1, "Dial Reset",
    """
A circular dial has positions 0 through 127. It starts at 64. The input has one
rotation per line: an `L` or `R` followed by a positive number of clicks.

A rotation left decreases the position; a rotation right increases it. Positions
wrap around the circle. Count how many rotations end with the dial pointing at 0. Do not return the
first rotation index; count every rotation that ends at 0.
""",
    [("R64", "1"), ("R64\nR128", "2"), ("L64", "1")],
)
def gen_alt_2025_01(rng: random.Random) -> str:
    return "\n".join(f"{rng.choice('LR')}{rng.randint(1, 1500)}" for _ in range(rng.randint(1800, 2200)))


def solve_alt_2025_01(text: str) -> str:
    dial, count = 64, 0
    for line in text.split():
        distance = int(line[1:])
        dial = (dial + distance) % 128 if line[0] == "R" else (dial - distance) % 128
        count += dial == 0
    return str(count)


@alt(
    2025, 2, "Repeated Triples",
    """
The input is a comma-separated list of inclusive numeric ranges such as
`11-22,95-115`. A number is invalid when its decimal digits are a block repeated
exactly three times: `111`, `121212`, and `646464` are invalid, while `11` and
`123123` are not.

Find every invalid number in the ranges and report their sum.
""",
    [("1-200", "111"), ("100-1000", "4995")],
)
def gen_alt_2025_02(rng: random.Random) -> str:
    candidates: list[tuple[int, int]] = []
    for _ in range(300):
        length = rng.randint(1, 6)
        base = rng.randint(10 ** (length - 1), 10**length - 1)
        repeated = base * (10 ** (2 * length) + 10**length + 1)
        spread = rng.randint(0, 1000)
        candidates.append((max(1, repeated - spread), repeated + spread))
    for _ in range(80):
        lo = rng.randint(1, 10**15)
        candidates.append((lo, lo + rng.randint(1, 10**6)))
    candidates.sort()
    disjoint = []
    last = -1
    for lo, hi in candidates:
        if lo > last:
            disjoint.append((lo, hi))
            last = hi
    if len(disjoint) < 120:
        raise RuntimeError("not enough disjoint ranges")
    ranges = sorted(rng.sample(disjoint, 120))
    return ",".join(f"{lo}-{hi}" for lo, hi in ranges)


def solve_alt_2025_02(text: str) -> str:
    total = set()
    for chunk in text.replace("\n", "").split(","):
        lo_text, hi_text = chunk.split("-")
        lo, hi = int(lo_text), int(hi_text)
        for length in range(1, len(str(hi)) // 3 + 2):
            mult = 10 ** (2 * length) + 10**length + 1
            first = max(10 ** (length - 1), (lo + mult - 1) // mult)
            last = min(10**length - 1, hi // mult)
            total.update(d * mult for d in range(first, last + 1))
    return str(sum(total))


@alt(
    2025, 3, "Power Cells",
    """
Each input line is a bank of digits from 1 to 9. From each bank, select exactly
three digits without changing their order. The bank's value is the three-digit
number formed by those digits.

Report the sum of the largest possible value from every bank.
""",
    [("12345\n98765", "1332")],
)
def gen_alt_2025_03(rng: random.Random) -> str:
    banks = []
    for _ in range(200):
        high = rng.randint(3, 9)
        low = rng.randint(1, high)
        prefix = [str(rng.randint(1, high - 1)) for _ in range(rng.randint(10, 40))]
        suffix = [str(rng.randint(1, low)) for _ in range(rng.randint(30, 70))]
        suffix[0] = str(low)
        banks.append("".join(prefix + [str(high), str(high - 1)] + suffix))
    return "\n".join(banks)


def solve_alt_2025_03(text: str) -> str:
    total = 0
    for bank in text.split():
        digits = [int(ch) for ch in bank]
        suffix_max = [0] * len(digits)
        for index in range(len(digits) - 1, -1, -1):
            suffix_max[index] = max(digits[index], suffix_max[index + 1] if index + 1 < len(digits) else 0)
        best = 0
        for i in range(len(digits) - 2):
            for j in range(i + 1, len(digits) - 1):
                best = max(best, digits[i] * 100 + digits[j] * 10 + suffix_max[j + 1])
        total += best
    return str(total)


@alt(
    2025, 4, "Roll Count",
    """
The input is a rectangular grid of `@` (roll) and `.` (empty) cells. A roll is
accessible when at most two of its eight surrounding cells also contain a roll.

Count the accessible rolls.
""",
    [("...\n.@.\n...", "1"), ("@@@\n@@@\n@@@", "0")],
)
def gen_alt_2025_04(rng: random.Random) -> str:
    return "\n".join("".join("@" if rng.random() < 0.45 else "." for _ in range(100)) for _ in range(100))


def solve_alt_2025_04(text: str) -> str:
    grid = text.split()
    height, width = len(grid), len(grid[0])
    count = 0
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell != "@":
                continue
            neighbours = sum(
                grid[y + dy][x + dx] == "@"
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dx or dy) and 0 <= x + dx < width and 0 <= y + dy < height
            )
            count += neighbours <= 2
    return str(count)


@alt(
    2025, 5, "Inventory Window",
    """
The input starts with fresh-ID ranges, one per line, as `lo-hi`. These ranges are
half-open: `lo` is included and `hi` is excluded. After a blank line come
available IDs, one per line.

Count how many available IDs fall inside at least one fresh range.
""",
    [("3-5\n10-14\n\n3\n4\n5\n10\n14", "3")],
)
def gen_alt_2025_05(rng: random.Random) -> str:
    ranges = []
    for _ in range(150):
        lo = rng.randint(1, 10**12)
        ranges.append((lo, lo + rng.randint(1, 10**9)))
    available = set(rng.sample(range(1, 10**12), 500))
    while len(available) < 800:
        available.add(rng.randint(1, 10**12))
    lines = [f"{lo}-{hi}" for lo, hi in ranges] + [""] + [str(v) for v in available]
    return "\n".join(lines)


def solve_alt_2025_05(text: str) -> str:
    ranges_text, available_text = text.split("\n\n", 1)
    ranges = [tuple(map(int, line.split("-"))) for line in ranges_text.split()]
    return str(sum(any(lo <= int(v) < hi for lo, hi in ranges) for v in available_text.split()))


@alt(
    2025, 6, "Swapped Worksheet",
    """
The input is a worksheet: the first rows are numbers laid out in columns, and
the last row holds each problem's operator. Each problem is a column group of
numbers, separated by a blank column. The operators are deliberately swapped:
`+` now means multiply the numbers in that problem, and `*` now means add them.

For each problem, apply the swapped operator, then report the sum of all
problem results.
""",
    [("12  3\n 4  5\n+   *", "56")],
)
def gen_alt_2025_06(rng: random.Random) -> str:
    return base.gen_2025_06(rng)


def solve_alt_2025_06(text: str) -> str:
    total = 0
    for operator, numbers in base._split_worksheet(text):
        values = list(map(int, numbers))
        total += base._product(values) if operator == "+" else sum(values)
    return str(total)


@alt(
    2025, 7, "Exit Beams",
    """
The input is a rectangular grid. A beam starts at `S` and travels downward.
When it reaches a `^` splitter, it stops there. Two new beams appear in the
row immediately below the splitter, at columns `x-1` and `x+1`, and continue
downward. A `^` in the original splitter's row is not triggered by these newly spawned
beams. However, if the starting cell in the row below contains `^`, that
splitter is triggered immediately, because the spawned beam is in that row.

Report the number of distinct columns that contain at least one beam when the
beams reach the bottom edge of the grid.
""",
    [("S\n.", "1"), (".S.\n.^.\n...", "2")],
)
def gen_alt_2025_07(rng: random.Random) -> str:
    return base.gen_2025_07(rng)


def solve_alt_2025_07(text: str) -> str:
    grid = text.splitlines()
    active = {grid[0].index("S")}
    for y in range(1, len(grid)):
        nxt = set()
        for x in active:
            if grid[y][x] == "^":
                nxt.update((x - 1, x + 1))
            else:
                nxt.add(x)
        active = nxt
    return str(len(active))


@alt(
    2025, 8, "Short Circuits",
    """
The input lists 3D points, one `x,y,z` per line. Consider the **500 closest
pairs** of points in increasing straight-line distance. For each pair, connect
the two points unless they are already in the same circuit.

Afterward, multiply together the sizes of the three largest circuits.
""",
    [(
        "162,817,812\n57,618,57\n906,360,560\n592,479,940\n352,342,300\n466,668,158\n542,29,236\n431,825,988\n739,650,466\n52,470,668\n216,146,977\n819,987,18\n117,168,530\n805,96,715\n346,949,466\n970,615,88\n941,993,340\n862,61,35\n984,92,344\n425,690,689",
        "40",
        {"pairs": 10},
    )],
)
def gen_alt_2025_08(rng: random.Random) -> str:
    return base.gen_2025_08(rng)


def solve_alt_2025_08(text: str, pairs: int = 500) -> str:
    points = [tuple(map(int, line.split(","))) for line in text.split()]
    edges = []
    for i, (x1, y1, z1) in enumerate(points):
        for j in range(i + 1, len(points)):
            x2, y2, z2 = points[j]
            edges.append(((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2, i, j))
    edges.sort()
    parent = list(range(len(points)))
    size = [1] * len(points)

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for _, i, j in edges[:pairs]:
        a, b = find(i), find(j)
        if a != b:
            parent[b] = a
            size[a] += size[b]
    largest = sorted((size[i] for i in range(len(points)) if find(i) == i), reverse=True)[:3]
    return str(base._product(largest))


@alt(
    2025, 9, "Wide Screen",
    """
The input lists 2D points, one `x,y` per line. Two points can be opposite corners
of an axis-aligned rectangle. Its width is the absolute X difference and its
height is the absolute Y difference, so its perimeter is twice the sum of those
two differences.

Report the largest possible rectangle perimeter.
""",
    [("0,0\n0,3\n3,0\n3,3", "12")],
)
def gen_alt_2025_09(rng: random.Random) -> str:
    return base.gen_2025_09(rng)


def solve_alt_2025_09(text: str) -> str:
    points = [tuple(map(int, line.split(","))) for line in text.split()]
    best = 0
    for i, (x1, y1) in enumerate(points):
        for x2, y2 in points[i + 1:]:
            best = max(best, 2 * (abs(x1 - x2) + abs(y1 - y2)))
    return str(best)


@alt(
    2025, 10, "Easy Machines",
    """
Each line describes a machine: a `[lights]` target, zero or more `(buttons)`,
and a `{joltages}` list. Button indices are zero-based and pressing a button
toggles the listed lights.

Count how many machines can reach their target in at most two button presses.
""",
    [("[#.] (0) (1)", "1"), ("[#.] (1)", "0")],
)
def gen_alt_2025_10(rng: random.Random) -> str:
    return base.gen_2025_10(rng)


def solve_alt_2025_10(text: str) -> str:
    count = 0
    for target, buttons in base._parse_machines(text):
        queue = deque([(0, 0)])
        seen = {0}
        found = False
        while queue:
            state, presses = queue.popleft()
            if state == target:
                found = True
                break
            if presses == 2:
                continue
            for button in buttons:
                nxt = state ^ button
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, presses + 1))
        count += found
    return str(count)


@alt(
    2025, 11, "Even Routes",
    """
Each line is `name: targets...`, describing directed edges from that device to
the listed devices. Data flows only forward.

Count the paths from `you` to `out` that use an even number of edges.
""",
    [("you: a b\na: out\nb: out", "2"), ("you: out", "0")],
)
def gen_alt_2025_11(rng: random.Random) -> str:
    edges: dict[str, list[str]] = {}
    for line in base.gen_2025_11(rng).splitlines():
        name, _, targets = line.partition(":")
        edges[name.strip()] = targets.split()
    first = rng.choice(edges["you"])
    edges["you"].append(rng.choice(edges[first]))
    return "\n".join(f"{name}: {' '.join(targets)}" for name, targets in edges.items())


def solve_alt_2025_11(text: str) -> str:
    edges = {}
    for line in text.splitlines():
        name, _, targets = line.partition(":")
        edges[name.strip()] = targets.split()

    def count(node: str, parity: int) -> int:
        if node == "out":
            return int(parity == 0)
        return sum(count(target, 1 - parity) for target in edges.get(node, []))

    return str(count("you", 0))


@alt(
    2025, 12, "Tight Packing",
    """
The input lists present shapes and grid regions. A region line gives its width,
height, and how many of each shape it must hold, in shape-index order; presents
can be rotated and flipped.

Count the regions that **cannot** fit all of their listed presents.
""",
    [("0:\n##\n##\n\n3x3: 4\n4x4: 4", "1")],
)
def gen_alt_2025_12(rng: random.Random) -> str:
    return base.gen_2025_12(rng)


def solve_alt_2025_12(text: str) -> str:
    shapes, regions = base._parse_farm(text)
    return str(sum(not base._fits(width, height, counts, shapes) for width, height, counts in regions))


# ==============================================================================
# 2026
# ==============================================================================

@alt(
    2026, 1, "Common Crates",
    """
The input is a list of integer IDs, one per line. Find the four IDs that appear
most often. If counts tie, prefer the smaller ID.

Report the product of those four IDs.
""",
    [("1\n1\n2\n2\n3\n3\n4\n4", "24")],
)
def gen_alt_2026_01(rng: random.Random) -> str:
    return base.gen_2026_01(rng)


def solve_alt_2026_01(text: str) -> str:
    counts = Counter(text.split())
    top = sorted(counts.items(), key=lambda item: (-item[1], int(item[0])))[:4]
    return str(base._product([int(identifier) for identifier, _ in top]))


@alt(
    2026, 2, "Waypoint Start",
    """
Waypoints repeat in the color order `roygbv`. The robot starts at a **blue**
waypoint. The input is a string of color letters; each instruction moves the
robot forward to the next waypoint of that color.

Report the total distance traveled.
""",
    [("o", "3"), ("b", "6")],
)
def gen_alt_2026_02(rng: random.Random) -> str:
    return base.gen_2026_02(rng)


def solve_alt_2026_02(text: str) -> str:
    colors = base.COLORS
    position = colors.index("b")
    distance = 0
    for color in text.strip():
        target = colors.index(color)
        step = (target - position) % 6 or 6
        distance += step
        position = target
    return str(distance)


@alt(
    2026, 3, "Tree Rectangles",
    """
The input is a grid where `#` is a tree and `.` is empty. Count axis-aligned
rectangles whose four corners are trees. The rectangle may have any positive
width and height.
""",
    [("##\n##", "1"), ("###\n###\n###", "9")],
)
def gen_alt_2026_03(rng: random.Random) -> str:
    return base.gen_2026_03(rng)


def solve_alt_2026_03(text: str) -> str:
    rows = base._tree_rows(text)
    total = 0
    for top in range(len(rows)):
        for bottom in range(top + 1, len(rows)):
            shared = rows[top] & rows[bottom]
            columns = shared.bit_count()
            total += columns * (columns - 1) // 2
    return str(total)


@alt(
    2026, 4, "Short Barcodes",
    """
Each input line is a barcode made of the colors `r`, `o`, `y`, `g`, `b`, `v`,
with `?` marking an unknown color. A printer repeats a short instruction
sequence cyclically to produce a barcode of the required length; `?` matches any
color.

Count how many barcodes can be produced with an instruction sequence whose
**length is at most two**.
""",
    [("rgbrgbrgbr\n?rv\n??b?????\n???", "3")],
)
def gen_alt_2026_04(rng: random.Random) -> str:
    return base.gen_2026_04(rng)


def solve_alt_2026_04(text: str) -> str:
    count = 0
    for barcode in text.split():
        for period in range(1, len(barcode) + 1):
            fixed: dict[int, str] = {}
            possible = True
            for index, color in enumerate(barcode):
                if color == "?":
                    continue
                slot = index % period
                if fixed.setdefault(slot, color) != color:
                    possible = False
                    break
            if possible:
                if period <= 2:
                    count += 1
                break
    return str(count)


@alt(
    2026, 5, "Four Presses",
    """
A device starts at 0. The input lists buttons in these forms:

- `[A]`: append digit A, or set the value to A when it is 0
- `[*A]`: multiply the value by A
- `[/A]`: divide the value by A, rounding down
- `[A->B]`: replace every digit A with B
- `[oct]`: replace the value with the digits of its octal representation
- `[bksp]`: remove the rightmost digit; a one-digit value becomes 0

Find every distinct number reachable with at most **four** button presses and
report their sum.
""",
    [("[1]", "1234")],
)
def gen_alt_2026_05(rng: random.Random) -> str:
    return base.gen_2026_05(rng)


def solve_alt_2026_05(text: str) -> str:
    buttons = re.findall(r"\[(.*?)\]", text)
    reachable = {0}
    for _ in range(4):
        reachable |= {base._press(value, button) for value in reachable for button in buttons}
    return str(sum(reachable))


@alt(
    2026, 6, "Corner Lights",
    """
Each line is `id-neighbours` describing an undirected grid of lights. Report the
product of the IDs of the lights that have exactly two distinct neighbours.
""",
    [("7-8\n6-9,8\n1-4,6\n5-7,6,2\n9-2,4\n3-1\n8-3", "168")],
)
def gen_alt_2026_06(rng: random.Random) -> str:
    return base.gen_2026_06(rng)


def solve_alt_2026_06(text: str) -> str:
    graph = base._airfield(text)
    corners = sorted(node for node, neighbours in graph.items() if len(neighbours) == 2)
    return str(base._product(corners))


@alt(
    2026, 7, "Mirrored Cache",
    """
The input contains coordinate instructions:

- `X is at x,y` gives X's absolute coordinates.
- `X is dx,dy from Y` places X at Y plus the offset.
- `X is between Y and Z` places X at the midpoint of Y and Z, rounded down
  toward negative infinity when the midpoint is not an integer.

There are many unrelated instructions; only the component containing `SHOVEL`
matters. Resolve them to find `SHOVEL`, then mirror the result across the Y
axis: the reported point is `(-x, y)`.
""",
    [
        ("A is at 0,0\nSHOVEL is +2,+4 from A", "-2,4"),
        ("A is at 0,0\nB is at 3,0\nSHOVEL is between A and B", "-1,0"),
    ],
    kind="coords",
)
def gen_alt_2026_07(rng: random.Random) -> str:
    return base.gen_2026_07(rng)


def solve_alt_2026_07(text: str) -> str:
    coords: dict[str, tuple[int, int]] = {}
    offsets: list[tuple[str, int, int, str]] = []
    midpoints: list[tuple[str, str, str]] = []
    for line in text.splitlines():
        at = re.fullmatch(r"(\w+) is at (-?\d+),(-?\d+)", line)
        if at:
            coords[at.group(1)] = (int(at.group(2)), int(at.group(3)))
            continue
        offset = re.fullmatch(r"(\w+) is ([+-]\d+),([+-]\d+) from (\w+)", line)
        if offset:
            offsets.append((offset.group(1), int(offset.group(2)), int(offset.group(3)), offset.group(4)))
            continue
        middle = re.fullmatch(r"(\w+) is between (\w+) and (\w+)", line)
        if middle:
            midpoints.append((middle.group(1), middle.group(2), middle.group(3)))
            continue
        raise ValueError(f"Unrecognized instruction: {line}")

    changed = True
    while changed:
        changed = False
        for name, dx, dy, source in offsets:
            if source in coords and name not in coords:
                coords[name] = (coords[source][0] + dx, coords[source][1] + dy)
                changed = True
        for name, first, second in midpoints:
            if first in coords and second in coords and name not in coords:
                coords[name] = (
                    (coords[first][0] + coords[second][0]) // 2,
                    (coords[first][1] + coords[second][1]) // 2,
                )
                changed = True

    x, y = coords["SHOVEL"]
    return f"{-x},{y}"


@alt(
    2026, 8, "Forward Pass",
    """
A seed string is extended one step at a time. On step N, copy N characters
starting at index N-1 to the end of the string **in forward order**. The input
gives the seed, password start, and password length. The start is a **1-based**
position.

Extract the requested substring.
""",
    [("Seed: abc\nPassword start: 1\nPassword length: 5", "abcab")],
    kind="text",
)
def gen_alt_2026_08(rng: random.Random) -> str:
    return base.gen_2026_08(rng)


def solve_alt_2026_08(text: str) -> str:
    seed = re.search(r"seed:\s*([a-z]+)", text, re.I).group(1)
    start = int(re.search(r"password start:\s*(\d+)", text, re.I).group(1))
    length = int(re.search(r"password length:\s*(\d+)", text, re.I).group(1))
    value = seed
    step = 1
    while len(value) < start + length - 1:
        value += value[step - 1:step - 1 + step]
        step += 1
    return value[start - 1:start - 1 + length]


@alt(
    2026, 9, "Double Print",
    """
The input is a partially damaged grid of circuit traces. Each non-`#` cell is
one of six pipe tiles:

- `|`: opens north and south
- `-`: opens east and west
- `F`: opens south and east
- `7`: opens south and west
- `L`: opens north and east
- `J`: opens north and west

A `.` is a damaged tile whose shape is unknown. A tile is valid only when every
opening touches an opening of its neighbor, and no opening points into a `#` or
outside the grid. Deduce the tiles that have exactly one shape consistent with
all constraints.

The values below are **already the doubled base times**; use them directly and
do not double them again: `|`=4, `-`=6, `F`=10, `7`=14, `L`=22, `J`=26. A tile's
print time is its listed base time multiplied by `1 + row + 1000 * column`, where rows and columns are
**0-based**. Report the total print time for every non-`#` tile in the fully
deduced grid, including tiles that were already known.
""",
    [("F-7\n|#|\nL-J", "100208")],
)
def gen_alt_2026_09(rng: random.Random) -> str:
    return base.gen_2026_09(rng)


def solve_alt_2026_09(text: str) -> str:
    _, domain = base._deduce_board(text)
    total = 0
    for (y, x), candidates in domain.items():
        if len(candidates) == 1:
            tile = next(iter(candidates))
            total += 2 * base.PRINT_TIME[tile] * (1 + y + 1000 * x)
    return str(total)

# ==============================================================================
# Build
# ==============================================================================

RUN_PY_HEADER = '''"""
AoC-Alt - original rewordings and altered mechanics inspired by Advent of Code.

Each step runs in its own fresh workspace with only that step's generated input.
The model writes the final answer to answer.txt. Expected answers are stored as
SHA-256 digests; plaintext answers never enter the sandbox.

This file is executed from stdin inside the sandbox and is never written to the
workspace.
"""

import hashlib
import os
import re

from eval.tests.framework import Step, Test, custom_check


PUZZLES = [
'''

RUN_PY_FOOTER = ''']


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _candidates(kind: str, raw: str) -> list[str]:
    if kind == "int":
        raw = re.sub(r"(?<=\\d)[,_](?=\\d)", "", raw)
        return re.findall(r"-?\\d+", raw)
    if kind == "coords":
        numbers = [int(value) for value in re.findall(r"-?\\d+", raw)]
        return [f"{numbers[i]},{numbers[i + 1]}" for i in range(len(numbers) - 1)]
    return [word.lower() for word in re.findall(r"[A-Za-z]+", raw)]


def _check(kind: str, answer_sha256: str):
    def validate(workspace_dir: str) -> tuple[bool, str]:
        path = os.path.join(workspace_dir, "answer.txt")
        if not os.path.isfile(path):
            return False, "Expected answer.txt but it was not created."
        with open(path, encoding="utf-8", errors="ignore") as handle:
            raw = handle.read()
        if len(raw) > 100:
            return False, "answer.txt must contain only the final answer (100 characters max)."
        candidates = set(_candidates(kind, raw))
        if len(candidates) != 1:
            return False, "answer.txt must contain exactly one answer."
        if _digest(candidates.pop()) == answer_sha256:
            return True, "answer.txt contains the correct answer."
        return False, "answer.txt does not contain the correct answer."

    return custom_check(validate)


TEST = Test(
    name="AoC-Alt",
    isolate_steps=True,
    steps=[
        Step(
            name=f"{puzzle['year']} Day {puzzle['day']:02d}: {puzzle['title']}",
            prompt=puzzle["prompt"],
            assets_dir=f"steps/{puzzle['year']}-{puzzle['day']:02d}",
            checks=[_check(puzzle["kind"], puzzle["answer_sha256"])],
        )
        for puzzle in PUZZLES
    ],
)
'''


def validate_examples() -> None:
    resolve_generators()
    for puzzle in PUZZLES:
        for example in puzzle.examples:
            source, expected, *extra = example
            got = puzzle.solve(source, **(extra[0] if extra else {}))
            if got != expected:
                raise SystemExit(
                    f"{puzzle.year} day {puzzle.day} example failed: got {got!r}, want {expected!r}"
                )


def build() -> None:
    validate_examples()
    steps_dir = TEST_DIR / "steps"
    if steps_dir.exists():
        shutil.rmtree(steps_dir)

    entries = []
    for puzzle in PUZZLES:
        base_seed = 20260000 + puzzle.year * 100 + puzzle.day
        prompt = _prompt(puzzle.prompt)
        for attempt in range(100):
            rng = random.Random(base_seed + attempt)
            text = puzzle.generate(rng)
            answer = puzzle.solve(text)
            if not _answer_in_prompt(puzzle.kind, answer, prompt):
                break
        else:
            raise SystemExit(f"{puzzle.year} day {puzzle.day}: could not avoid answer leak")

        digest = hashlib.sha256(_answer_text(puzzle.kind, answer).encode()).hexdigest()
        path = steps_dir / puzzle.key / "input.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        entries.append((puzzle, digest, prompt))
        print(f"{puzzle.year} day {puzzle.day:02d} {puzzle.title}: answer {answer[:30]}", flush=True)

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    with (TEST_DIR / "run.py").open("w", encoding="utf-8") as handle:
        handle.write(RUN_PY_HEADER)
        for puzzle, digest, prompt in entries:
            handle.write("    {\n")
            handle.write(f'        "year": {puzzle.year},\n')
            handle.write(f'        "day": {puzzle.day},\n')
            handle.write(f'        "title": {puzzle.title!r},\n')
            handle.write(f'        "kind": {puzzle.kind!r},\n')
            handle.write(f'        "answer_sha256": {digest!r},\n')
            handle.write(f'        "prompt": {prompt!r},\n')
            handle.write("    },\n")
        handle.write(RUN_PY_FOOTER)
    print(f"wrote {len(entries)} steps to {TEST_DIR / 'run.py'}")


if __name__ == "__main__":
    build()
