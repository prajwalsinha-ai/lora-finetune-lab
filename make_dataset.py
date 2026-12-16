"""Generate the synthetic ticket dataset.

Synthetic on purpose and labelled as such: the point of this repo
is the fine-tuning workflow and the before/after measurement, not
a claim about real support data. Templates with varied wording,
names, products and urgency signals produce a few hundred rows.
Swap in real tickets in the same JSONL shape and nothing else
changes.

  python make_dataset.py --rows 400 --out examples/tickets.jsonl
"""

import argparse
import json
import random

NAMES = ["Aarav", "Priya", "Marcus", "Elena", "Tom", "Sofia",
         "Kenji", "Fatima", "Lucas", "Mia", "Raj", "Anna"]
PRODUCTS = ["the dashboard", "the mobile app", "our workspace",
            "the export tool", "the API", "the billing page"]

TEMPLATES = [
    # (category, priority, message, summary)
    ("billing", "normal",
     "Hi, I was charged twice for {product} this month. Can you refund the duplicate?",
     "Customer charged twice and asks for a refund."),
    ("billing", "high",
     "Our card was declined and {product} stopped working for the whole team. We need this fixed today.",
     "Card declined, team locked out, needs same-day fix."),
    ("billing", "low",
     "Where can I download invoices for {product} from last year?",
     "Customer asks where to download old invoices."),
    ("billing", "urgent",
     "You charged us 10x the agreed amount and our account is overdrawn. Reverse this now.",
     "Tenfold overcharge overdrew the account, urgent reversal needed."),
    ("technical", "high",
     "{product} crashes every time I open it since the update. I have a deadline today.",
     "App crashes on open after update, deadline today."),
    ("technical", "normal",
     "The export from {product} comes out empty when I filter by date. Is that a known bug?",
     "Filtered export returns empty file."),
    ("technical", "urgent",
     "Production is down. {product} returns 500 errors for every request and customers are affected.",
     "Production outage with 500 errors affecting customers."),
    ("technical", "low",
     "Minor thing: the tooltip on {product} is cut off on small screens.",
     "Tooltip clipped on small screens."),
    ("account", "normal",
     "I need to change the email address on our {product} account to a new domain.",
     "Customer wants to change account email domain."),
    ("account", "high",
     "Our admin left the company and nobody can access {product} settings. How do we recover ownership?",
     "Admin departed, team needs ownership recovery."),
    ("account", "urgent",
     "Someone unknown logged into our {product} account and changed the password. Lock it now.",
     "Suspected account takeover, lock requested."),
    ("account", "low",
     "Can I add a second seat to {product} for a part-time teammate?",
     "Customer asks about adding a seat."),
    ("other", "low",
     "Love {product}. Do you have a public roadmap for next year?",
     "Customer asks about the public roadmap."),
    ("other", "normal",
     "We are evaluating {product} for a team of 50. Who can talk pricing and migration?",
     "Prospect wants pricing and migration discussion."),
    ("other", "low",
     "Small typo on your homepage, the word pricing is spelled wrong.",
     "Customer reports a homepage typo."),
]

OPENERS = ["", "Hello, ", "Hi team, ", "Good morning. ",
           "Please help. ", "Quick question: "]
CLOSERS = ["", " Thanks.", " Please advise.", " Waiting for your reply.",
           " This is {name}.", " Regards, {name}."]


def generate(rows, seed=7):
    rng = random.Random(seed)
    out, seen = [], set()
    while len(out) < rows:
        category, priority, message, summary = rng.choice(TEMPLATES)
        text = (rng.choice(OPENERS)
                + message.format(product=rng.choice(PRODUCTS))
                + rng.choice(CLOSERS).format(name=rng.choice(NAMES)))
        if text in seen:
            continue
        seen.add(text)
        out.append({"instruction": text,
                    "output": {"category": category,
                               "priority": priority,
                               "summary": summary}})
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=400)
    parser.add_argument("--out", default="examples/tickets.jsonl")
    args = parser.parse_args()
    rows = generate(args.rows)
    with open(args.out, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print("wrote %d rows to %s" % (len(rows), args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
