"""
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
    {
        "year": 2025,
        "day": 1,
        "title": 'Dial Reset',
        "kind": 'int',
        "answer_sha256": '8527a891e224136950ff32ca212b45bc93f69fbb801c3b1ebedac52775f99e61',
        "prompt": 'A circular dial has positions 0 through 127. It starts at 64. The input has one\nrotation per line: an `L` or `R` followed by a positive number of clicks.\n\nA rotation left decreases the position; a rotation right increases it. Positions\nwrap around the circle. Count how many rotations end with the dial pointing at 0. Do not return the\nfirst rotation index; count every rotation that ends at 0.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 2,
        "title": 'Repeated Triples',
        "kind": 'int',
        "answer_sha256": 'cb0baee17d7baabe6ca9ff25d2abbdbc11835a3c2ae31f9cbd8c9f9de71ac81d',
        "prompt": 'The input is a comma-separated list of inclusive numeric ranges such as\n`11-22,95-115`. A number is invalid when its decimal digits are a block repeated\nexactly three times: `111`, `121212`, and `646464` are invalid, while `11` and\n`123123` are not.\n\nFind every invalid number in the ranges and report their sum.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 3,
        "title": 'Power Cells',
        "kind": 'int',
        "answer_sha256": '9fa20a5bfcaa2188f668dc6bf425cdd08cc5079b022f2343d844d23f853f36a4',
        "prompt": "Each input line is a bank of digits from 1 to 9. From each bank, select exactly\nthree digits without changing their order. The bank's value is the three-digit\nnumber formed by those digits.\n\nReport the sum of the largest possible value from every bank.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.",
    },
    {
        "year": 2025,
        "day": 4,
        "title": 'Roll Count',
        "kind": 'int',
        "answer_sha256": 'e18037f42fd038fa9b51c6234fa4f332fa681c14653c9852fdf9a0a501bbac24',
        "prompt": 'The input is a rectangular grid of `@` (roll) and `.` (empty) cells. A roll is\naccessible when at most two of its eight surrounding cells also contain a roll.\n\nCount the accessible rolls.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 5,
        "title": 'Inventory Window',
        "kind": 'int',
        "answer_sha256": 'da4ea2a5506f2693eae190d9360a1f31793c98a1adade51d93533a6f520ace1c',
        "prompt": 'The input starts with fresh-ID ranges, one per line, as `lo-hi`. These ranges are\nhalf-open: `lo` is included and `hi` is excluded. After a blank line come\navailable IDs, one per line.\n\nCount how many available IDs fall inside at least one fresh range.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 6,
        "title": 'Swapped Worksheet',
        "kind": 'int',
        "answer_sha256": 'b009f8d68a38046615bb2ef1b1cca6cf2fc95f2921cb48c4c4e2e9ba414eb943',
        "prompt": "The input is a worksheet: the first rows are numbers laid out in columns, and\nthe last row holds each problem's operator. Each problem is a column group of\nnumbers, separated by a blank column. The operators are deliberately swapped:\n`+` now means multiply the numbers in that problem, and `*` now means add them.\n\nFor each problem, apply the swapped operator, then report the sum of all\nproblem results.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.",
    },
    {
        "year": 2025,
        "day": 7,
        "title": 'Exit Beams',
        "kind": 'int',
        "answer_sha256": '2858dcd1057d3eae7f7d5f782167e24b61153c01551450a628cee722509f6529',
        "prompt": "The input is a rectangular grid. A beam starts at `S` and travels downward.\nWhen it reaches a `^` splitter, it stops there. Two new beams appear in the\nrow immediately below the splitter, at columns `x-1` and `x+1`, and continue\ndownward. A `^` in the original splitter's row is not triggered by these newly spawned\nbeams. However, if the starting cell in the row below contains `^`, that\nsplitter is triggered immediately, because the spawned beam is in that row.\n\nReport the number of distinct columns that contain at least one beam when the\nbeams reach the bottom edge of the grid.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.",
    },
    {
        "year": 2025,
        "day": 8,
        "title": 'Short Circuits',
        "kind": 'int',
        "answer_sha256": '5d85be4cc5af40a7cf2c4f0818d92689c185fdea6566745ef26305d80413f483',
        "prompt": 'The input lists 3D points, one `x,y,z` per line. Consider the **500 closest\npairs** of points in increasing straight-line distance. For each pair, connect\nthe two points unless they are already in the same circuit.\n\nAfterward, multiply together the sizes of the three largest circuits.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 9,
        "title": 'Wide Screen',
        "kind": 'int',
        "answer_sha256": '390797e1f0b8f216b8ec90293637ad63f2c66da4f6a90d0ce4d22c7596205af3',
        "prompt": 'The input lists 2D points, one `x,y` per line. Two points can be opposite corners\nof an axis-aligned rectangle. Its width is the absolute X difference and its\nheight is the absolute Y difference, so its perimeter is twice the sum of those\ntwo differences.\n\nReport the largest possible rectangle perimeter.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 10,
        "title": 'Easy Machines',
        "kind": 'int',
        "answer_sha256": '02d20bbd7e394ad5999a4cebabac9619732c343a4cac99470c03e23ba2bdc2bc',
        "prompt": 'Each line describes a machine: a `[lights]` target, zero or more `(buttons)`,\nand a `{joltages}` list. Button indices are zero-based and pressing a button\ntoggles the listed lights.\n\nCount how many machines can reach their target in at most two button presses.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 11,
        "title": 'Even Routes',
        "kind": 'int',
        "answer_sha256": '4103f0a4e707b1c7bebbc42809ab0ace8dd3f56d844d7903bfe9f95a2ccc6972',
        "prompt": 'Each line is `name: targets...`, describing directed edges from that device to\nthe listed devices. Data flows only forward.\n\nCount the paths from `you` to `out` that use an even number of edges.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2025,
        "day": 12,
        "title": 'Tight Packing',
        "kind": 'int',
        "answer_sha256": 'd4735e3a265e16eee03f59718b9b5d03019c07d8b6c51f90da3a666eec13ab35',
        "prompt": 'The input lists present shapes and grid regions. A region line gives its width,\nheight, and how many of each shape it must hold, in shape-index order; presents\ncan be rotated and flipped.\n\nCount the regions that **cannot** fit all of their listed presents.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 1,
        "title": 'Common Crates',
        "kind": 'int',
        "answer_sha256": '20d14d7354d4df7803edc46993ae290e1a2de635a8c65f649faf02f41bab166a',
        "prompt": 'The input is a list of integer IDs, one per line. Find the four IDs that appear\nmost often. If counts tie, prefer the smaller ID.\n\nReport the product of those four IDs.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 2,
        "title": 'Waypoint Start',
        "kind": 'int',
        "answer_sha256": '05d1a5f8ec530483bd42ed0f7ee9dab1e69394aecfa621a409b67cb502a127fd',
        "prompt": 'Waypoints repeat in the color order `roygbv`. The robot starts at a **blue**\nwaypoint. The input is a string of color letters; each instruction moves the\nrobot forward to the next waypoint of that color.\n\nReport the total distance traveled.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 3,
        "title": 'Tree Rectangles',
        "kind": 'int',
        "answer_sha256": 'bf47cdeaed2e470125caeffbdee6d410fbd435e20290cc7bde775add37ae7e89',
        "prompt": 'The input is a grid where `#` is a tree and `.` is empty. Count axis-aligned\nrectangles whose four corners are trees. The rectangle may have any positive\nwidth and height.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 4,
        "title": 'Short Barcodes',
        "kind": 'int',
        "answer_sha256": 'a68b412c4282555f15546cf6e1fc42893b7e07f271557ceb021821098dd66c1b',
        "prompt": 'Each input line is a barcode made of the colors `r`, `o`, `y`, `g`, `b`, `v`,\nwith `?` marking an unknown color. A printer repeats a short instruction\nsequence cyclically to produce a barcode of the required length; `?` matches any\ncolor.\n\nCount how many barcodes can be produced with an instruction sequence whose\n**length is at most two**.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 5,
        "title": 'Four Presses',
        "kind": 'int',
        "answer_sha256": '01e2f1da00bd1109c4b122e44573eb0808a7059a55cd11ffd27d1b0f1c775aad',
        "prompt": 'A device starts at 0. The input lists buttons in these forms:\n\n- `[A]`: append digit A, or set the value to A when it is 0\n- `[*A]`: multiply the value by A\n- `[/A]`: divide the value by A, rounding down\n- `[A->B]`: replace every digit A with B\n- `[oct]`: replace the value with the digits of its octal representation\n- `[bksp]`: remove the rightmost digit; a one-digit value becomes 0\n\nFind every distinct number reachable with at most **four** button presses and\nreport their sum.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 6,
        "title": 'Corner Lights',
        "kind": 'int',
        "answer_sha256": 'eac1a3e4930d02d67387ce68851c65892e319a8c43d4983ea2be6467f4df6a06',
        "prompt": 'Each line is `id-neighbours` describing an undirected grid of lights. Report the\nproduct of the IDs of the lights that have exactly two distinct neighbours.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 7,
        "title": 'Mirrored Cache',
        "kind": 'coords',
        "answer_sha256": '9f85ffe20b6c9ef6617a6032c980be52f0301c2eab527a5e74616c1b5274288d',
        "prompt": "The input contains coordinate instructions:\n\n- `X is at x,y` gives X's absolute coordinates.\n- `X is dx,dy from Y` places X at Y plus the offset.\n- `X is between Y and Z` places X at the midpoint of Y and Z, rounded down\n  toward negative infinity when the midpoint is not an integer.\n\nThere are many unrelated instructions; only the component containing `SHOVEL`\nmatters. Resolve them to find `SHOVEL`, then mirror the result across the Y\naxis: the reported point is `(-x, y)`.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.",
    },
    {
        "year": 2026,
        "day": 8,
        "title": 'Forward Pass',
        "kind": 'text',
        "answer_sha256": 'e65632bb52b489b8a556682162a88ba0f3fba3a378f16228ceaca983d70b59c9',
        "prompt": 'A seed string is extended one step at a time. On step N, copy N characters\nstarting at index N-1 to the end of the string **in forward order**. The input\ngives the seed, password start, and password length. The start is a **1-based**\nposition.\n\nExtract the requested substring.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.',
    },
    {
        "year": 2026,
        "day": 9,
        "title": 'Double Print',
        "kind": 'int',
        "answer_sha256": '34a962dd0cdd75bc0f178128b8d93765293be4866069137ae02ea213d2292b3e',
        "prompt": "The input is a partially damaged grid of circuit traces. Each non-`#` cell is\none of six pipe tiles:\n\n- `|`: opens north and south\n- `-`: opens east and west\n- `F`: opens south and east\n- `7`: opens south and west\n- `L`: opens north and east\n- `J`: opens north and west\n\nA `.` is a damaged tile whose shape is unknown. A tile is valid only when every\nopening touches an opening of its neighbor, and no opening points into a `#` or\noutside the grid. Deduce the tiles that have exactly one shape consistent with\nall constraints.\n\nThe values below are **already the doubled base times**; use them directly and\ndo not double them again: `|`=4, `-`=6, `F`=10, `7`=14, `L`=22, `J`=26. A tile's\nprint time is its listed base time multiplied by `1 + row + 1000 * column`, where rows and columns are\n**0-based**. Report the total print time for every non-`#` tile in the fully\ndeduced grid, including tiles that were already known.\n\nThe input is in `input.txt`. Write ONLY the final answer to `answer.txt`. No explanations, labels, or extra output.",
    },
]


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _candidates(kind: str, raw: str) -> list[str]:
    if kind == "int":
        raw = re.sub(r"(?<=\d)[,_](?=\d)", "", raw)
        return re.findall(r"-?\d+", raw)
    if kind == "coords":
        numbers = [int(value) for value in re.findall(r"-?\d+", raw)]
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
