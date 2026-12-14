"""Generate backend/src/project_c/benchmarks/data/synthetic_hard_v1.json.

Every ground-truth answer is computed here by exact brute force / arithmetic, never typed by hand,
so the dataset can be audited by re-running this script.
"""

import json
from datetime import date
from fractions import Fraction
from itertools import product
from math import comb, factorial, lcm
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / "backend/src/project_c/benchmarks/data/synthetic_hard_v1.json"


def is_prime(n: int) -> bool:
    return n > 1 and all(n % p for p in range(2, int(n**0.5) + 1))


items = []


def add(question: str, answer, difficulty: int = 4) -> None:
    if isinstance(answer, Fraction):
        answer = str(float(answer)).rstrip("0").rstrip(".")
    items.append(
        {"id": f"hard-{len(items) + 1:02d}", "difficulty": difficulty, "answer": str(answer), "question": question}
    )


add("How many trailing zeros does 100! (100 factorial) have when written in base 10?",
    len(str(factorial(100))) - len(str(factorial(100)).rstrip("0")))
add("How many integers from 1 to 1000 inclusive are divisible by 3 or by 5, but not by both?",
    sum((n % 3 == 0) != (n % 5 == 0) for n in range(1, 1001)))
add("What are the last two digits of 7^2026? Give them as a number from 0 to 99.", pow(7, 2026, 100))
add("What is the remainder when 3^1000 is divided by 17?", pow(3, 1000, 17))
add("How many distinct arrangements are there of all the letters of the word MISSISSIPPI?",
    factorial(11) // (factorial(4) * factorial(4) * factorial(2)))
add("What is the sum of all positive divisors of 360?", sum(d for d in range(1, 361) if 360 % d == 0))
add("What is the sum of the decimal digits of 2^100?", sum(map(int, str(2**100))))
add("How many prime numbers are there between 200 and 300?", sum(is_prime(n) for n in range(201, 300)))
add("Compute 487 * 639.", 487 * 639, 3)
add("When two fair six-sided dice are rolled, how many of the 36 ordered outcomes have a sum that is a prime number?",
    sum(is_prime(a + b) for a, b in product(range(1, 7), repeat=2)))
add("How many 4-digit positive integers (1000 to 9999) have digits that sum to 10?",
    sum(sum(map(int, str(n))) == 10 for n in range(1000, 10000)))
add("How many Sundays are there in the year 2028? (2028 is a leap year.)",
    sum(1 for d in range(1, 367) if date.fromordinal(date(2028, 1, 1).toordinal() + d - 1).weekday() == 6))
tank = 1 / (Fraction(1, 6) + Fraction(1, 8) - Fraction(1, 12))
add("A tank is filled by pipe A alone in 6 hours and by pipe B alone in 8 hours. Pipe C alone would empty the full tank "
    "in 12 hours. If the tank starts empty and all three pipes are opened at the same time, how many hours does it take "
    "to fill? Give a decimal number.", tank)
add("How many subsets of {1, 2, ..., 12} have the property that no two elements in the subset are consecutive integers "
    "(the empty set counts)?",
    sum(1 for m in range(1 << 12) if m & (m >> 1) == 0))
add("In how many ways can 10 identical candies be distributed among 4 children if every child must receive at least 2 candies?",
    comb(10 - 8 + 3, 3))
add("What is the smallest positive integer that is divisible by every integer from 1 to 20?",
    lcm(*range(1, 21)))

OUT.write_text(json.dumps({"revision": "synthetic-hard-v1", "items": items}, indent=1, ensure_ascii=False) + "\n")
print(f"wrote {len(items)} items to {OUT}")
for it in items:
    print(it["id"], it["answer"], "|", it["question"][:70])
