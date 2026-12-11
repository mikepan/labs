"""
build_advent.py - Scrape the Advent of Code puzzles and build the agentic test suite.

Each puzzle keeps its original wording; only the puzzle input is generated locally
because AoC inputs are personal and never appear on the public puzzle page. Each
step runs in a fresh workspace and session with only that day's input.
Community solutions are the reference for each algorithm, starting with the 2025
day 1 thread:
https://www.reddit.com/r/adventofcode/comments/1pb3y8p/2025_day_1_solutions/
A local solver validates every generated instance and bakes a SHA-256 digest of
its answer into the test definition. Solver code and plaintext answers never reach
the sandbox workspace.

Usage:
    uv run python eval/tools/build_advent.py
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import html
from pathlib import Path
import random
import re
import time
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_DIR = REPO_ROOT / "eval" / "tests" / "test5"
CACHE_DIR = Path("/tmp/advent_cache")
USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0 Safari/537.36"
)


# ==============================================================================
# Prompt scraping
# ==============================================================================

def _fetch_raw(year: int, day: int) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{year}-{day:02d}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    url = f"https://adventofcode.com/{year}/day/{day}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw = resp.read().decode("utf-8", "ignore")
    cache.write_text(raw, encoding="utf-8")
    time.sleep(0.5)
    return raw


def _article(year: int, day: int) -> str:
    raw = _fetch_raw(year, day)
    match = re.search(r'<article class="day-desc">(.*?)</article>', raw, re.S)
    if not match:
        raise RuntimeError(f"No puzzle article for {year} day {day}")
    return match.group(1)


def fetch_code_blocks(year: int, day: int) -> list[str]:
    return [
        html.unescape(re.sub(r"<[^>]+>", "", block))
        for block in re.findall(r"<pre><code>(.*?)</code></pre>", _article(year, day), re.S)
    ]


def fetch_puzzle(year: int, day: int) -> str:
    return render_article(_article(year, day))


def render_article(fragment: str) -> str:
    """Render AoC's article HTML as markdown-ish text, preserving code spacing."""
    blocks: list[str] = []

    def stash(match: re.Match) -> str:
        code = html.unescape(re.sub(r"<[^>]+>", "", match.group(1)))
        blocks.append(code.rstrip("\n"))
        return f"\n\n\x00CODE{len(blocks) - 1}\x00\n\n"

    text = re.sub(r"<pre><code>(.*?)</code></pre>", stash, fragment, flags=re.S)
    text = re.sub(r"<pre>(.*?)</pre>", stash, text, flags=re.S)
    text = re.sub(
        r"<h2>(.*?)</h2>",
        lambda m: "\n\n" + html.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip() + "\n\n",
        text,
        flags=re.S,
    )
    text = re.sub(r"<li>", "\n- ", text)
    text = re.sub(r"</p>", "\n\n", text)
    text = re.sub(r"<br\s*/?>", "\n", text)
    text = re.sub(r"<em>(.*?)</em>", lambda m: "*" + m.group(1) + "*", text, flags=re.S)
    text = re.sub(r"<strong>(.*?)</strong>", lambda m: "**" + m.group(1) + "**", text, flags=re.S)
    text = re.sub(
        r"<code>(.*?)</code>",
        lambda m: "`" + html.unescape(re.sub(r"<[^>]+>", "", m.group(1))) + "`",
        text,
        flags=re.S,
    )
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    for i, code in enumerate(blocks):
        text = text.replace(f"\x00CODE{i}\x00", f"```\n{code}\n```")
    return text.strip()


# ==============================================================================
# Registry
# ==============================================================================

@dataclass
class Example:
    answer: str
    block: int | None = None
    input: str | None = None
    kwargs: dict = field(default_factory=dict)


@dataclass
class Puzzle:
    year: int
    day: int
    title: str
    examples: list[Example]
    generate: object
    solve: object
    kind: str = "int"  # int | coords | text


PUZZLES: list[Puzzle] = []


def case(year: int, day: int, title: str, examples: list[Example], kind: str = "int"):
    """Register a solve function together with the puzzle it answers."""
    def wrap(solve):
        PUZZLES.append(
            Puzzle(
                year=year,
                day=day,
                title=title,
                examples=examples,
                generate=globals()[f"gen_{year}_{day:02d}"],
                solve=solve,
                kind=kind,
            )
        )
        return solve

    return wrap


# ==============================================================================
# 2025
# ==============================================================================

# Cross-checked against the day 1 solutions thread linked in the module docstring.
def gen_2025_01(rng: random.Random) -> str:
    return "\n".join(f"{rng.choice('LR')}{rng.randint(1, 999)}" for _ in range(rng.randint(1800, 2200)))


@case(2025, 1, "Secret Entrance", [Example(block=0, answer="3")])
def solve_2025_01(text: str) -> str:
    dial, count = 50, 0
    for line in text.split():
        distance = int(line[1:])
        dial = (dial + distance) % 100 if line[0] == "R" else (dial - distance) % 100
        count += dial == 0
    return str(count)


def gen_2025_02(rng: random.Random) -> str:
    candidates: list[tuple[int, int]] = []
    for _ in range(300):
        length = rng.randint(1, 6)
        base = rng.randint(10 ** (length - 1), 10**length - 1)
        repeated = base * (10**length + 1)
        spread = rng.randint(0, 1000)
        candidates.append((max(1, repeated - spread), repeated + spread))
    for _ in range(80):
        lo = rng.randint(1, 10**12)
        candidates.append((lo, lo + rng.randint(1, 10**6)))

    candidates.sort()
    disjoint: list[tuple[int, int]] = []
    last = -1
    for lo, hi in candidates:
        if lo > last:
            disjoint.append((lo, hi))
            last = hi
    if len(disjoint) < 120:
        raise RuntimeError("Not enough disjoint gift-shop ranges")

    ranges = rng.sample(disjoint, 120)
    ranges.sort()
    return ",".join(f"{lo}-{hi}" for lo, hi in ranges)


@case(2025, 2, "Gift Shop", [Example(block=0, answer="1227775554")])
def solve_2025_02(text: str) -> str:
    total = set()
    for chunk in text.replace("\n", "").split(","):
        lo_text, hi_text = chunk.split("-")
        lo, hi = int(lo_text), int(hi_text)
        for length in range(1, len(str(hi)) // 2 + 2):
            mult = 10**length + 1
            first = max(10 ** (length - 1), (lo + mult - 1) // mult)
            last = min(10**length - 1, hi // mult)
            total.update(d * mult for d in range(first, last + 1))
    return str(sum(total))


def gen_2025_03(rng: random.Random) -> str:
    banks = []
    for _ in range(200):
        high = rng.randint(2, 9)
        low = rng.randint(1, high)
        prefix = [str(rng.randint(1, high - 1)) for _ in range(rng.randint(10, 40))]
        suffix = [str(rng.randint(1, low)) for _ in range(rng.randint(30, 70))]
        suffix[0] = str(low)
        banks.append("".join(prefix + [str(high)] + suffix))
    return "\n".join(banks)


@case(2025, 3, "Lobby", [Example(block=0, answer="357")])
def solve_2025_03(text: str) -> str:
    total = 0
    for bank in text.split():
        best = 0
        for i, first in enumerate(bank[:-1]):
            best = max(best, int(first) * 10 + int(max(bank[i + 1 :])))
        total += best
    return str(total)


def gen_2025_04(rng: random.Random) -> str:
    return "\n".join(
        "".join("@" if rng.random() < 0.45 else "." for _ in range(100)) for _ in range(100)
    )


@case(2025, 4, "Printing Department", [Example(block=0, answer="13")])
def solve_2025_04(text: str) -> str:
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
            count += neighbours < 4
    return str(count)


def gen_2025_05(rng: random.Random) -> str:
    ranges = []
    for _ in range(150):
        lo = rng.randint(1, 10**12)
        ranges.append((lo, lo + rng.randint(0, 10**9)))
    available = set(rng.sample(range(1, 10**12), 500))
    while len(available) < 800:
        available.add(rng.randint(1, 10**12))
    lines = [f"{lo}-{hi}" for lo, hi in ranges] + [""] + [str(v) for v in available]
    return "\n".join(lines)


@case(2025, 5, "Cafeteria", [Example(block=0, answer="3")])
def solve_2025_05(text: str) -> str:
    ranges_text, available_text = text.split("\n\n", 1)
    ranges = [tuple(map(int, line.split("-"))) for line in ranges_text.split()]
    return str(sum(any(lo <= int(v) <= hi for lo, hi in ranges) for v in available_text.split()))


def _split_worksheet(text: str) -> list[tuple[str, list[str]]]:
    """Return (operator, number strings) for every problem on the worksheet."""
    lines = text.splitlines()
    width = max(len(line) for line in lines)
    lines = [line.ljust(width) for line in lines]
    operator_row = lines[-1]
    number_rows = lines[:-1]

    blocks: list[tuple[int, int]] = []
    start = None
    for column in range(width):
        occupied = operator_row[column] != " " or any(row[column] != " " for row in number_rows)
        if occupied and start is None:
            start = column
        elif not occupied and start is not None:
            blocks.append((start, column))
            start = None
    if start is not None:
        blocks.append((start, width))

    return [
        (operator_row[first:last].strip(), [row[first:last].strip() for row in number_rows if row[first:last].strip()])
        for first, last in blocks
    ]


def gen_2025_06(rng: random.Random) -> str:
    rows = 4
    problems = [(rng.choice("+*"), [str(rng.randint(1, 999)) for _ in range(rows)]) for _ in range(300)]
    widths = [max(len(n) for n in numbers) for _, numbers in problems]
    number_lines = [
        " ".join(numbers[row].rjust(width) for (_, numbers), width in zip(problems, widths))
        for row in range(rows)
    ]
    operator_line = " ".join(operator.ljust(width) for (operator, _), width in zip(problems, widths))
    return "\n".join(number_lines + [operator_line])


@case(2025, 6, "Trash Compactor", [Example(block=0, answer="4277556")])
def solve_2025_06(text: str) -> str:
    total = 0
    for operator, numbers in _split_worksheet(text):
        values = list(map(int, numbers))
        total += sum(values) if operator == "+" else _product(values)
    return str(total)


def _product(values: list[int]) -> int:
    result = 1
    for value in values:
        result *= value
    return result


def gen_2025_07(rng: random.Random) -> str:
    width = height = 151
    grid = [["."] * width for _ in range(height)]
    grid[0][width // 2] = "S"
    active = {width // 2}
    for y in range(1, height):
        nxt = set()
        for x in sorted(active):
            if 1 <= x < width - 1 and rng.random() < 0.28:
                grid[y][x] = "^"
                nxt.update((x - 1, x + 1))
            else:
                nxt.add(x)
        active = nxt
    return "\n".join("".join(row) for row in grid)


@case(2025, 7, "Laboratories", [Example(block=0, answer="21")])
def solve_2025_07(text: str) -> str:
    grid = text.splitlines()
    active = {grid[0].index("S")}
    splits = 0
    for y in range(1, len(grid)):
        nxt = set()
        for x in active:
            if grid[y][x] == "^":
                splits += 1
                nxt.update((x - 1, x + 1))
            else:
                nxt.add(x)
        active = nxt
    return str(splits)


def gen_2025_08(rng: random.Random) -> str:
    while True:
        points = set()
        while len(points) < 1000:
            points.add((rng.randint(0, 1_000_000), rng.randint(0, 1_000_000), rng.randint(0, 1_000_000)))
        points = list(points)
        edges = []
        for i, (x1, y1, z1) in enumerate(points):
            for j in range(i + 1, len(points)):
                x2, y2, z2 = points[j]
                edges.append(((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2, i, j))
        edges.sort()
        if len({distance for distance, _, _ in edges[:1001]}) == 1001:
            return "\n".join(f"{x},{y},{z}" for x, y, z in points)


@case(2025, 8, "Playground", [Example(block=0, answer="40", kwargs={"pairs": 10})])
def solve_2025_08(text: str, pairs: int = 1000) -> str:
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

    return str(_product(sorted((size[i] for i in range(len(points)) if find(i) == i), reverse=True)[:3]))


def gen_2025_09(rng: random.Random) -> str:
    points = set()
    while len(points) < 500:
        points.add((rng.randint(0, 1000), rng.randint(0, 1000)))
    return "\n".join(f"{x},{y}" for x, y in points)


@case(2025, 9, "Movie Theater", [Example(block=0, answer="50")])
def solve_2025_09(text: str) -> str:
    points = [tuple(map(int, line.split(","))) for line in text.split()]
    best = 0
    for i, (x1, y1) in enumerate(points):
        for x2, y2 in points[i + 1 :]:
            best = max(best, (abs(x1 - x2) + 1) * (abs(y1 - y2) + 1))
    return str(best)


def _parse_machines(text: str) -> list[tuple[int, list[int]]]:
    machines = []
    for line in text.splitlines():
        lights = re.search(r"\[(.*?)\]", line).group(1)
        target = sum(1 << i for i, ch in enumerate(lights) if ch == "#")
        buttons = [
            sum(1 << int(index) for index in group.split(",") if group)
            for group in re.findall(r"\((.*?)\)", line)
        ]
        machines.append((target, buttons))
    return machines


def gen_2025_10(rng: random.Random) -> str:
    lines = []
    for _ in range(200):
        light_count = 10
        buttons = []
        for _ in range(rng.randint(8, 12)):
            indices = rng.sample(range(light_count), rng.randint(1, 4))
            buttons.append(indices)
        target = 0
        for button in buttons:
            if rng.random() < 0.4:
                for index in button:
                    target ^= 1 << index
        lights = "".join("#" if target >> i & 1 else "." for i in range(light_count))
        wiring = " ".join(f"({','.join(map(str, button))})" for button in buttons)
        joltages = ",".join(str(rng.randint(1, 20)) for _ in range(rng.randint(4, 6)))
        lines.append(f"[{lights}] {wiring} {{{joltages}}}")
    return "\n".join(lines)


@case(2025, 10, "Factory", [Example(block=0, answer="7")])
def solve_2025_10(text: str) -> str:
    total = 0
    for target, buttons in _parse_machines(text):
        queue = deque([(0, 0)])
        seen = {0}
        while queue:
            state, presses = queue.popleft()
            if state == target:
                total += presses
                break
            for button in buttons:
                nxt = state ^ button
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append((nxt, presses + 1))
    return str(total)


def gen_2025_11(rng: random.Random) -> str:
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    names = set()
    while len(names) < 90:
        names.add("".join(rng.choice(alphabet) for _ in range(3)))
    names.discard("out")
    names.discard("you")
    names = sorted(names)
    layers = [names[i * 8 : (i + 1) * 8] for i in range(10)]

    edges: dict[str, list[str]] = {}
    for i, layer in enumerate(layers):
        for name in layer:
            edges[name] = ["out"] if i == len(layers) - 1 else rng.sample(layers[i + 1], rng.randint(2, 3))
    edges["you"] = rng.sample(layers[0], 3)
    edges["out"] = []
    sources = ["you"] + [name for layer in layers for name in layer]
    return "\n".join(f"{name}: {' '.join(edges[name])}" for name in sources if edges[name])


@case(2025, 11, "Reactor", [Example(block=0, answer="5")])
def solve_2025_11(text: str) -> str:
    edges = {}
    for line in text.splitlines():
        name, _, targets = line.partition(":")
        edges[name.strip()] = targets.split()

    memo: dict[str, int] = {}

    def count(node: str) -> int:
        if node == "out":
            return 1
        if node not in memo:
            memo[node] = sum(count(target) for target in edges.get(node, []))
        return memo[node]

    return str(count("you"))


def _shape_variants(shape: frozenset[tuple[int, int]]) -> set[frozenset[tuple[int, int]]]:
    variants = set()
    points = list(shape)
    for flipped in (False, True):
        for rotation in range(4):
            transformed = []
            for r, c in points:
                if flipped:
                    c = -c
                for _ in range(rotation):
                    r, c = c, -r
                transformed.append((r, c))
            min_r = min(r for r, _ in transformed)
            min_c = min(c for _, c in transformed)
            variants.add(frozenset((r - min_r, c - min_c) for r, c in transformed))
    return variants


def _parse_farm(text: str) -> tuple[dict[int, frozenset[tuple[int, int]]], list[tuple[int, int, list[int]]]]:
    shapes: dict[int, frozenset[tuple[int, int]]] = {}
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        match = re.fullmatch(r"(\d+):", lines[index].strip())
        if not match:
            index += 1
            continue
        shape_index = int(match.group(1))
        index += 1
        cells = []
        row = 0
        while (
            index < len(lines)
            and lines[index].strip()
            and not re.fullmatch(r"\d+:", lines[index].strip())
            and not re.fullmatch(r"\d+x\d+:.*", lines[index].strip())
        ):
            cells.extend((row, col) for col, ch in enumerate(lines[index]) if ch == "#")
            row += 1
            index += 1
        shapes[shape_index] = frozenset(cells)

    regions = []
    for match in re.finditer(r"(\d+)x(\d+):\s*([\d ]+)", text):
        width, height = int(match.group(1)), int(match.group(2))
        counts = list(map(int, match.group(3).split()))
        regions.append((width, height, counts))
    return shapes, regions


def _fits(width: int, height: int, counts: list[int], shapes: dict[int, frozenset[tuple[int, int]]]) -> bool:
    presents = [index for index, count in enumerate(counts) for _ in range(count)]
    variants = {index: _shape_variants(shapes[index]) for index in set(presents)}
    if any(not variants[index] for index in presents):
        return False
    if sum(len(shapes[index]) for index in presents) > width * height:
        return False

    placements: dict[int, list[int]] = {}
    for index in set(presents):
        masks = set()
        for variant in variants[index]:
            shape_h = max(r for r, _ in variant) + 1
            shape_w = max(c for _, c in variant) + 1
            for dy in range(height - shape_h + 1):
                for dx in range(width - shape_w + 1):
                    masks.add(sum(1 << ((r + dy) * width + c + dx) for r, c in variant))
        if not masks:
            return False
        placements[index] = sorted(masks)

    order = sorted(presents, key=lambda index: len(placements[index]))

    def search(position: int, occupied: int, floor: int) -> bool:
        if position == len(order):
            return True
        remaining = sum(len(shapes[index]) for index in order[position:])
        if width * height - occupied.bit_count() < remaining:
            return False
        index = order[position]
        same_shape = position and order[position - 1] == index
        for mask in placements[index]:
            if mask & occupied or (same_shape and mask < floor):
                continue
            if search(position + 1, occupied | mask, mask if same_shape else -1):
                return True
        return False

    return search(0, 0, -1)


def gen_2025_12(rng: random.Random) -> str:
    canonical: set[tuple[tuple[int, int], ...]] = set()
    while len(canonical) < 6:
        cells = {(rng.randint(0, 2), rng.randint(0, 2))}
        while len(cells) < 6:
            r, c = rng.choice(list(cells))
            dr, dc = rng.choice([(0, 1), (0, -1), (1, 0), (-1, 0)])
            candidate = (r + dr, c + dc)
            if 0 <= candidate[0] <= 2 and 0 <= candidate[1] <= 2:
                cells.add(candidate)
        canonical.add(min(tuple(sorted(variant)) for variant in _shape_variants(frozenset(cells))))
    variants = [frozenset(shape) for shape in sorted(canonical)]

    lines = []
    for index, shape in enumerate(variants):
        height = max(r for r, _ in shape) + 1
        width = max(c for _, c in shape) + 1
        lines.append(f"{index}:")
        for r in range(height):
            lines.append("".join("#" if (r, c) in shape else "." for c in range(width)))
        lines.append("")

    for _ in range(15):
        width = rng.randint(8, 10)
        height = rng.randint(8, 10)
        counts = [0] * 6
        for _ in range(rng.randint(3, 6)):
            counts[rng.randrange(6)] += 1
        lines.append(f"{width}x{height}: {' '.join(map(str, counts))}")

    for _ in range(5):
        width = rng.randint(4, 6)
        height = rng.randint(4, 6)
        limit = max(1, width * height // 6)
        counts = [0] * 6
        for _ in range(rng.randint(max(1, limit - 2), limit + 1)):
            counts[rng.randrange(6)] += 1
        lines.append(f"{width}x{height}: {' '.join(map(str, counts))}")
    return "\n".join(lines)


@case(2025, 12, "Christmas Tree Farm", [Example(block=0, answer="2")])
def solve_2025_12(text: str) -> str:
    shapes, regions = _parse_farm(text)
    return str(sum(_fits(width, height, counts, shapes) for width, height, counts in regions))



# ==============================================================================
# 2026
# ==============================================================================

def gen_2026_01(rng: random.Random) -> str:
    counts: dict[int, int] = {}
    for identifier, count in zip(rng.sample(range(10000, 100000), 3), (500, 400, 300)):
        counts[identifier] = count
    while len(counts) < 150:
        identifier = rng.randint(10000, 99999)
        if identifier not in counts:
            counts[identifier] = rng.randint(1, 250)
    lines = [str(identifier) for identifier, count in counts.items() for _ in range(count)]
    rng.shuffle(lines)
    return "\n".join(lines)


@case(2026, 1, "Dusty Shed", [Example(block=0, answer="186276")])
def solve_2026_01(text: str) -> str:
    counts = Counter(text.split())
    top = sorted(counts.items(), key=lambda item: (-item[1], int(item[0])))[:3]
    return str(_product([int(identifier) for identifier, _ in top]))


COLORS = "roygbv"


def gen_2026_02(rng: random.Random) -> str:
    return "".join(rng.choice(COLORS) for _ in range(10000))


@case(
    2026, 2, "Fulminating Farmland",
    [
        Example(input="obbvb", answer="16"),
        Example(input="roygbv", answer="11"),
        Example(input="vbgyor", answer="30"),
        Example(input="vvvvvv", answer="35"),
    ],
)
def solve_2026_02(text: str) -> str:
    position = 0
    distance = 0
    for color in text.strip():
        target = COLORS.index(color)
        step = (target - position) % 6 or 6
        distance += step
        position = target
    return str(distance)


def _tree_rows(text: str) -> list[int]:
    rows = []
    for line in text.splitlines():
        mask = 0
        for column, cell in enumerate(line):
            if cell == "#":
                mask |= 1 << column
        rows.append(mask)
    return rows


def gen_2026_03(rng: random.Random) -> str:
    return "\n".join(
        "".join("#" if rng.random() < 0.5 else "." for _ in range(300)) for _ in range(300)
    )


@case(
    2026, 3, "Foggy Forest",
    [
        Example(block=9, answer="30"),
        Example(block=8, answer="5"),
        Example(block=0, answer="1"),
    ],
)
def solve_2026_03(text: str) -> str:
    rows = _tree_rows(text)
    total = 0
    for top in range(len(rows)):
        for bottom in range(top + 1, len(rows)):
            side = bottom - top
            shared = rows[top] & rows[bottom]
            total += (shared & (shared >> side)).bit_count()
    return str(total)


BARCODE_COLORS = "roygbv"


def gen_2026_04(rng: random.Random) -> str:
    lines = []
    for _ in range(1000):
        period = rng.randint(1, 30)
        pattern = "".join(rng.choice(BARCODE_COLORS) for _ in range(period))
        length = rng.randint(10, 80)
        barcode = (pattern * (length // period + 1))[:length]
        barcode = "".join("?" if rng.random() < 0.25 else ch for ch in barcode)
        lines.append(barcode)
    return "\n".join(lines)


@case(2026, 4, "Perilous Pier", [Example(block=0, answer="16")])
def solve_2026_04(text: str) -> str:
    total = 0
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
                total += period
                break
    return str(total)


def _press(value: int, button: str) -> int:
    if button == "oct":
        return int(oct(value)[2:])
    if button == "bksp":
        return 0 if value < 10 else value // 10
    if button.startswith("*"):
        return value * int(button[1:])
    if button.startswith("/"):
        return value // int(button[1:])
    if "->" in button:
        source, target = button.split("->")
        return int(str(value).replace(source, target))
    return int(button) if value == 0 else value * 10 + int(button)


def gen_2026_05(rng: random.Random) -> str:
    buttons = [
        f"[{rng.randint(0, 9)}]",
        f"[{rng.randint(1, 9)}]",
        f"[*{rng.randint(2, 9)}]",
        f"[/{rng.randint(2, 9)}]",
        f"[{rng.randint(0, 9)}->{rng.randint(0, 9)}]",
        "[oct]",
        "[bksp]",
        f"[{rng.randint(1, 9)}]",
    ]
    return " ".join(buttons)


@case(2026, 5, "Rhythmic Factory", [Example(block=0, answer="4268")])
def solve_2026_05(text: str) -> str:
    buttons = re.findall(r"\[(.*?)\]", text)
    reachable = {0}
    for _ in range(3):
        reachable |= {_press(value, button) for value in reachable for button in buttons}
    return str(sum(reachable))


def _airfield(text: str) -> dict[int, set[int]]:
    graph: dict[int, set[int]] = {}
    for line in text.split():
        source, _, targets = line.partition("-")
        source = int(source)
        neighbours = {int(target) for target in targets.split(",") if target}
        graph.setdefault(source, set()).update(neighbours)
        for target in neighbours:
            graph.setdefault(target, set()).add(source)
    return graph


def gen_2026_06(rng: random.Random) -> str:
    size = 51
    identifiers = list(range(1, size * size + 1))
    rng.shuffle(identifiers)
    at = {(row, column): identifiers[row * size + column] for row in range(size) for column in range(size)}
    graph = {node: set() for node in identifiers}
    for (row, column), node in at.items():
        for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            neighbour = at.get((row + dr, column + dc))
            if neighbour is not None:
                graph[node].add(neighbour)
    lines = []
    for node, neighbours in graph.items():
        ordered = list(neighbours)
        rng.shuffle(ordered)
        lines.append(f"{node}-{','.join(map(str, ordered))}")
    rng.shuffle(lines)
    return "\n".join(lines)


@case(2026, 6, "Obscured Airfield", [Example(block=0, answer="6")])
def solve_2026_06(text: str) -> str:
    graph = _airfield(text)
    corners = [node for node, neighbours in graph.items() if len(neighbours) == 2]

    def distances(start: int) -> dict[int, int]:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbour in graph[node]:
                if neighbour not in dist:
                    dist[neighbour] = dist[node] + 1
                    queue.append(neighbour)
        return dist

    origin = min(corners)
    from_origin = distances(origin)
    opposite = max(corners, key=from_origin.__getitem__)
    size = from_origin[opposite] // 2 + 1
    third = min(
        node
        for node in corners
        if node not in (origin, opposite) and from_origin[node] == size - 1
    )
    from_third = distances(third)

    middle = (size - 1) // 2
    for node in graph:
        x = (from_origin[node] + from_third[node] - (size - 1)) // 2
        y = from_origin[node] - x
        if (x, y) == (middle, middle):
            return str(node)
    raise ValueError("No middle light found")




def gen_2026_07(rng: random.Random) -> str:
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    used: set[str] = set()

    def new_name() -> str:
        while True:
            name = "".join(rng.choice(letters) for _ in range(rng.randint(1, 3)))
            if name not in used and name != "SHOVEL":
                used.add(name)
                return name

    lines = []
    known: dict[str, tuple[int, int]] = {}
    nodes: list[str] = []

    root = new_name()
    known[root] = (rng.randrange(-10000, 10000, 2), rng.randrange(-10000, 10000, 2))
    lines.append(f"{root} is at {known[root][0]},{known[root][1]}")
    nodes.append(root)

    for _ in range(50):
        parent = rng.choice(nodes)
        child = new_name()
        if len(nodes) >= 2 and rng.random() < 0.3:
            other = rng.choice(nodes)
            lines.append(f"{child} is between {parent} and {other}")
            known[child] = (
                (known[parent][0] + known[other][0]) // 2,
                (known[parent][1] + known[other][1]) // 2,
            )
        else:
            dx = rng.choice((-1, 1)) * rng.randrange(2, 500, 2)
            dy = rng.choice((-1, 1)) * rng.randrange(2, 500, 2)
            lines.append(f"{child} is {dx:+d},{dy:+d} from {parent}")
            known[child] = (known[parent][0] + dx, known[parent][1] + dy)
        nodes.append(child)

    parent = rng.choice(nodes)
    if rng.random() < 0.5 and len(nodes) >= 2:
        other = rng.choice(nodes)
        lines.append(f"SHOVEL is between {parent} and {other}")
        known["SHOVEL"] = (
            (known[parent][0] + known[other][0]) // 2,
            (known[parent][1] + known[other][1]) // 2,
        )
    else:
        dx = rng.choice((-1, 1)) * rng.randrange(2, 500, 2)
        dy = rng.choice((-1, 1)) * rng.randrange(2, 500, 2)
        lines.append(f"SHOVEL is {dx:+d},{dy:+d} from {parent}")
        known["SHOVEL"] = (known[parent][0] + dx, known[parent][1] + dy)

    decoys = 0
    decoy_names: list[str] = []
    while decoys < 500:
        if not decoy_names or rng.random() < 0.03:
            name = new_name()
            x, y = rng.randrange(-10000, 10000, 2), rng.randrange(-10000, 10000, 2)
            lines.append(f"{name} is at {x},{y}")
            known[name] = (x, y)
            decoy_names.append(name)
        else:
            parent = rng.choice(decoy_names)
            child = new_name()
            if rng.random() < 0.25 and len(decoy_names) >= 2:
                other = rng.choice(decoy_names[:-1])
                lines.append(f"{child} is between {parent} and {other}")
                known[child] = (
                    (known[parent][0] + known[other][0]) // 2,
                    (known[parent][1] + known[other][1]) // 2,
                )
            else:
                dx = rng.randrange(-500, 501, 2)
                dy = rng.randrange(-500, 501, 2)
                lines.append(f"{child} is {dx:+d},{dy:+d} from {parent}")
                known[child] = (known[parent][0] + dx, known[parent][1] + dy)
            decoy_names.append(child)
        decoys += 1

    rng.shuffle(lines)
    return "\n".join(lines)


@case(2026, 7, "Lava Flows", [Example(block=0, answer="10185,13797")], kind="coords")
def solve_2026_07(text: str) -> str:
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

        def learn(name: str, value: tuple[int, int]) -> None:
            nonlocal changed
            if name not in coords:
                coords[name] = value
                changed = True

        for name, dx, dy, source in offsets:
            if source in coords:
                x, y = coords[source]
                learn(name, (x + dx, y + dy))
            if name in coords:
                x, y = coords[name]
                learn(source, (x - dx, y - dy))
        for name, first, second in midpoints:
            if first in coords and second in coords:
                learn(name, ((coords[first][0] + coords[second][0]) // 2,
                             (coords[first][1] + coords[second][1]) // 2))
            if name in coords and first in coords:
                learn(second, (2 * coords[name][0] - coords[first][0],
                               2 * coords[name][1] - coords[first][1]))
            if name in coords and second in coords:
                learn(first, (2 * coords[name][0] - coords[second][0],
                              2 * coords[name][1] - coords[second][1]))

    x, y = coords["SHOVEL"]
    return f"{x},{y}"


def gen_2026_08(rng: random.Random) -> str:
    seed = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(8, 12)))
    start = rng.randint(500_000, 1_500_000)
    length = rng.randint(50, 100)
    return f"Seed: {seed}\nPassword start: {start}\nPassword length: {length}"


@case(2026, 8, "Word Pass", [Example(block=0, answer="dceacbed")], kind="text")
def solve_2026_08(text: str) -> str:
    seed = re.search(r"seed:\s*([a-z]+)", text, re.I).group(1)
    start = int(re.search(r"password start:\s*(\d+)", text, re.I).group(1))
    length = int(re.search(r"password length:\s*(\d+)", text, re.I).group(1))

    value = seed
    step = 1
    while len(value) < start + length - 1:
        value += value[step - 1 : step - 1 + step][::-1]
        step += 1
    return value[start - 1 : start - 1 + length]


TRACE_TILES = {
    "|": {"N", "S"},
    "-": {"E", "W"},
    "F": {"S", "E"},
    "7": {"S", "W"},
    "L": {"N", "E"},
    "J": {"N", "W"},
}
TRACE_NAMES = set(TRACE_TILES)
DIRECTIONS = {"N": (-1, 0), "S": (1, 0), "E": (0, 1), "W": (0, -1)}
OPPOSITE = {"N": "S", "S": "N", "E": "W", "W": "E"}
PRINT_TIME = {"|": 2, "-": 3, "F": 5, "7": 7, "L": 11, "J": 13}


def _deduce_board(text: str) -> tuple[int, dict]:
    grid = [row.ljust(max(len(line) for line in text.splitlines()), "#") for row in text.splitlines()]
    height, width = len(grid), len(grid[0])
    domain: dict[tuple[int, int], set[str]] = {}
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell != "#":
                domain[(y, x)] = set(TRACE_NAMES) if cell == "." else {cell}

    changed = True
    while changed:
        changed = False
        for (y, x), candidates in domain.items():
            for tile in list(candidates):
                open_dirs = TRACE_TILES[tile]
                compatible = True
                for direction, (dy, dx) in DIRECTIONS.items():
                    ny, nx = y + dy, x + dx
                    is_open = direction in open_dirs
                    if not (0 <= ny < height and 0 <= nx < width) or grid[ny][nx] == "#":
                        if is_open:
                            compatible = False
                            break
                    else:
                        other = OPPOSITE[direction]
                        if not any((other in TRACE_TILES[n]) == is_open for n in domain[(ny, nx)]):
                            compatible = False
                            break
                if not compatible:
                    candidates.remove(tile)
                    changed = True
            if not candidates:
                raise ValueError("Inconsistent mainboard")

    total = 0
    for (y, x), candidates in domain.items():
        if len(candidates) == 1:
            total += PRINT_TIME[next(iter(candidates))] * (1 + y + 1000 * x)
    return total, domain


def _draw_loop(grid: list[list[str]], x0: int, y0: int, x1: int, y1: int) -> None:
    for x in range(x0 + 1, x1):
        grid[y0][x] = "-"
        grid[y1][x] = "-"
    for y in range(y0 + 1, y1):
        grid[y][x0] = "|"
        grid[y][x1] = "|"
    grid[y0][x0] = "F"
    grid[y0][x1] = "7"
    grid[y1][x0] = "L"
    grid[y1][x1] = "J"


def gen_2026_09(rng: random.Random) -> str:
    width = height = 40
    grid = [["#"] * width for _ in range(height)]
    y = 1
    while y + 2 < height:
        block_h = min(rng.randint(3, 6), height - y - 1)
        x = 1
        while x + 2 < width:
            block_w = min(rng.randint(3, 6), width - x - 1)
            _draw_loop(grid, x, y, x + block_w - 1, y + block_h - 1)
            x += block_w + 1
        y += block_h + 1

    original = [row[:] for row in grid]
    trace_cells = [(row, column) for row in range(height) for column in range(width) if grid[row][column] != "#"]
    hidden = set(rng.sample(trace_cells, len(trace_cells) * 3 // 10))
    for row, column in hidden:
        grid[row][column] = "."

    text = "\n".join("".join(row) for row in grid)
    while True:
        _, domain = _deduce_board(text)
        ambiguous = [cell for cell in hidden if len(domain[cell]) > 1]
        if not ambiguous:
            return text
        for row, column in ambiguous:
            grid[row][column] = original[row][column]
            hidden.remove((row, column))
        text = "\n".join("".join(row) for row in grid)


@case(
    2026, 9, "Peaceful Parlor",
    [
        Example(block=0, answer="290521"),
        Example(block=5, answer="50104"),
        Example(block=6, answer="1853455"),
    ],
)
def solve_2026_09(text: str) -> str:
    return str(_deduce_board(text)[0])


# ==============================================================================
# Build
# ==============================================================================

RUN_PY_HEADER = '''"""
AoC - Advent of Code 2025 and 2026 (part one).

Each step runs in its own fresh workspace with only that day's generated puzzle
input. The model writes the final answer to answer.txt. Expected
answers are stored as SHA-256 digests; the plaintext never enters the test
definition or the sandbox.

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
    name="AoC",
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


def _prompt(puzzle: str) -> str:
    instruction = (
        "I've put the puzzle input at `input.txt`. "
        "WHEN YOU'RE DONE, WRITE ONLY THE FINAL ANSWER TO `answer.txt` AND NOTHING ELSE. "
        "NO EXPLANATIONS, NO LABELS, NO DEBUG OUTPUT, AND NO EXTRA NUMBERS."
    )
    return f"{puzzle}\n\n{instruction}"


def _answer_text(kind: str, answer: str) -> str:
    if kind == "int":
        return str(int(answer))
    if kind == "coords":
        x, y = answer.split(",")
        return f"{int(x)},{int(y)}"
    return answer.strip().lower()


def _answer_in_prompt(kind: str, answer: str, prompt: str) -> bool:
    if kind == "int":
        return str(int(answer)) in re.findall(r"-?\d+", prompt)
    if kind == "coords":
        return answer.replace(" ", "") in prompt.replace(" ", "")
    return answer.strip().lower() in re.findall(r"[A-Za-z]+", prompt.lower())


def validate_examples() -> None:
    for puzzle in PUZZLES:
        blocks = fetch_code_blocks(puzzle.year, puzzle.day) if any(e.block is not None for e in puzzle.examples) else []
        for example in puzzle.examples:
            source = example.input if example.input is not None else blocks[example.block]
            got = puzzle.solve(source, **example.kwargs)
            if got != example.answer:
                raise SystemExit(
                    f"{puzzle.year} day {puzzle.day} example failed: got {got!r}, want {example.answer!r}"
                )


def build() -> None:
    validate_examples()

    import shutil

    steps_dir = TEST_DIR / "steps"
    if steps_dir.exists():
        shutil.rmtree(steps_dir)
    shutil.rmtree(TEST_DIR / "inputs", ignore_errors=True)

    entries = []
    for puzzle in PUZZLES:
        base_seed = 20250000 + puzzle.year * 100 + puzzle.day
        prompt_source = fetch_puzzle(puzzle.year, puzzle.day)
        for attempt in range(100):
            rng = random.Random(base_seed + attempt)
            text = puzzle.generate(rng)
            answer = puzzle.solve(text)
            if not _answer_in_prompt(puzzle.kind, answer, prompt_source):
                break
        else:
            raise SystemExit(f"{puzzle.year} day {puzzle.day}: could not avoid leaking the answer into the prompt")

        digest = hashlib.sha256(_answer_text(puzzle.kind, answer).encode()).hexdigest()
        path = steps_dir / f"{puzzle.year}-{puzzle.day:02d}" / "input.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")

        prompt = _prompt(prompt_source)
        entries.append((puzzle, answer, digest, prompt))
        print(f"{puzzle.year} day {puzzle.day:02d} {puzzle.title}: answer {answer[:30]}", flush=True)

    TEST_DIR.mkdir(parents=True, exist_ok=True)
    with (TEST_DIR / "run.py").open("w", encoding="utf-8") as handle:
        handle.write(RUN_PY_HEADER)
        for puzzle, _, digest, prompt in entries:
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
