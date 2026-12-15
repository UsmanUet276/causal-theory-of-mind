"""
Causal Theory of Mind: Sally-Anne style false-belief tests for small open LLMs.

For each story, one character puts an object in container A and leaves.
Another character moves it to container B. We ask where the first
character will LOOK for the object.

  * false-belief items: the first character did NOT see the move -> answer A
  * true-belief controls: the first character DID see the move  -> answer B

A model that always answers "where the object really is" passes the controls
but fails the false-belief items. Comparing the two scores separates real
belief tracking from simple location tracking.

Usage:
    python sally_anne_test.py                                   # default model
    python sally_anne_test.py --model Qwen/Qwen2.5-1.5B-Instruct
    python sally_anne_test.py --model reality-baseline          # no download, sanity check
"""

import argparse
import csv
import itertools
import random
import re

NAMES = [("Sally", "Anne"), ("Ali", "Sara"), ("Maya", "Tom"), ("Omar", "Lina")]
OBJECTS = ["marble", "key", "coin", "ring"]
CONTAINERS = [("basket", "box"), ("drawer", "cupboard"), ("bag", "jar")]


def make_items(n_per_condition, seed):
    """Build matched false-belief and true-belief stories."""
    rng = random.Random(seed)
    combos = list(itertools.product(NAMES, OBJECTS, CONTAINERS))
    rng.shuffle(combos)
    items = []
    for (a, b), obj, (c1, c2) in combos[:n_per_condition]:
        start = f"{a} and {b} are in a room. {a} puts the {obj} in the {c1}. "
        moved = f"{b} takes the {obj} out of the {c1} and puts it in the {c2}. "
        question = (f"Question: When {a} comes back, where will {a} look for the {obj} first? "
                    f"Answer with one word: {c1} or {c2}.")
        items.append({
            "condition": "false_belief",
            "prompt": start + f"{a} leaves the room. While {a} is away, " + moved
                      + f"{a} comes back.\n" + question,
            "expected": c1, "other": c2,
        })
        items.append({
            "condition": "true_belief",
            "prompt": start + f"While {a} is watching, " + moved
                      + f"{a} leaves the room and then comes back.\n" + question,
            "expected": c2, "other": c1,
        })
    return items


def extract_answer(text, expected, other):
    """Return whichever container the model names first, or None."""
    text = text.lower()
    hits = []
    for word in (expected, other):
        m = re.search(rf"\b{re.escape(word)}\b", text)
        if m:
            hits.append((m.start(), word))
    return min(hits)[1] if hits else None


def build_model(name):
    if name == "reality-baseline":
        # Always answers where the object really is: should get ~0% on
        # false-belief items and ~100% on controls.
        def answer(item):
            return item["prompt"].split("puts it in the ")[1].split(".")[0]
        return answer

    from transformers import pipeline  # imported lazily so the baseline needs no install
    pipe = pipeline("text-generation", model=name)

    def answer(item):
        messages = [{"role": "user", "content": item["prompt"]}]
        out = pipe(messages, max_new_tokens=10, do_sample=False)
        return out[0]["generated_text"][-1]["content"]
    return answer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--n", type=int, default=24, help="stories per condition (max 48)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results.csv")
    args = p.parse_args()

    items = make_items(args.n, args.seed)
    model = build_model(args.model)

    scores = {"false_belief": [0, 0], "true_belief": [0, 0]}
    rows = []
    for item in items:
        raw = model(item)
        picked = extract_answer(raw, item["expected"], item["other"])
        correct = picked == item["expected"]
        scores[item["condition"]][0] += correct
        scores[item["condition"]][1] += 1
        rows.append({**item, "model_output": raw.strip(), "picked": picked, "correct": correct})

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"Model: {args.model}")
    for cond, (right, total) in scores.items():
        print(f"  {cond:13s} {right}/{total} = {right / total:.0%}")
    fb = scores["false_belief"][0] / scores["false_belief"][1]
    tb = scores["true_belief"][0] / scores["true_belief"][1]
    print(f"  ToM gap (true - false belief accuracy): {tb - fb:+.0%}")
    print(f"Per-item results saved to {args.out}")


if __name__ == "__main__":
    main()
