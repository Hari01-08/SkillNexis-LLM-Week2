"""Generate names from the saved Week 2 bigram model using only Python."""

import argparse
import json
import random
from pathlib import Path


def generate(model, starter, seed=42, min_length=4, max_length=10):
    """Keep the starter, sample one character at a time and stop at a dot."""
    if not (starter.isascii() and starter.isalpha()):
        raise ValueError("Use a starter containing only letters A-Z.")
    if not 1 <= min_length <= max_length or len(starter) >= max_length:
        raise ValueError("The starter must leave room for at least one new letter.")

    alphabet = model["vocabulary"]
    rows = model["probabilities"]
    rng = random.Random(seed)
    name = starter.lower()
    min_length = max(min_length, len(name) + 1)
    while len(name) < max_length:
        row = rows[alphabet.index(name[-1])].copy()
        if len(name) < min_length:
            row[alphabet.index(".")] = 0.0
        letter = rng.choices(alphabet, weights=row, k=1)[0]
        if letter == ".":
            break
        name += letter
    return name.capitalize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("starter", help="One to nine letters, e.g. H or Ha")
    parser.add_argument("--count", type=int, default=5, help="Names to print (1-100)")
    parser.add_argument("--seed", type=int, default=42, help="First random seed")
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("Choose a count from 1 to 100.")
    path = Path(__file__).resolve().parent / "model" / "bigram.json"
    model = json.loads(path.read_text(encoding="utf-8"))
    try:
        for i in range(args.count):
            print(generate(model, args.starter, seed=args.seed + i))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
