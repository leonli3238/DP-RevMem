"""A live local question -> released view -> tokens demo, using a single shared budget."""

import argparse
from pathlib import Path

from dp_revmem.extraction import Matcher, MiniLM, phases
from dp_revmem.reader import Reader
from dp_revmem.resources import reader_resources, resources, trace_name
from dp_revmem.snapshot import Budget, Router, SnapshotStore, freeze
from dp_revmem.traces import sessions, skip_masks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fp32-reader", action="store_true", help="use the full precision reader")
    args = parser.parse_args()
    root = Path("data")
    source, user = "deepseek", "user_a"
    resources(root, (source,))
    reader_resources(root, fp32=args.fp32_reader)
    encoder = MiniLM(root / "encoder")
    router, reader = Router(encoder), Reader(root / "reader", fp32=args.fp32_reader)
    stream = sessions(root, source, user, skip_masks(root)[trace_name(source, user)])
    store = SnapshotStore(Budget(total=2, limit=2))
    questions = (
        "Recommend how to travel by bus or train. Use my preferred number of alternatives.",
        "For my picnic I can take apples, grapes or pears. Which options do you recommend?",
    )
    snapshot = None
    for version, phase in enumerate(phases(stream, Matcher(encoder)), 1):
        snapshot = freeze(phase, snapshot)
        store.install(snapshot)  # public refresh clock, even without a change
        for q in questions:
            key = router.rank("personal", q)[0]
            released = store.read(key)
            assert store.read(key) is released  # a repeated read never draws new noise
            answer = reader.generate(q, released)
            print(f"v{version} | {key} | charges={store.charges}/2 | generic={released is None}")
            print(q, answer.text, sep="\n")


if __name__ == "__main__":
    main()
