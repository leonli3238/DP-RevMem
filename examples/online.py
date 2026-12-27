"""Eight public ticks, two episodes, one slot. Run from the installed project root."""

from pathlib import Path

from dp_revmem.extraction import Matcher, MiniLM
from dp_revmem.traces import Session
from dp_revmem.writer import SlotMemory


def main() -> None:
    # Public policy: do not select the slot, timing, or budget from user content.
    slot = "work_solution_breadth"
    memory = SlotMemory(slot, epsilon=2, tau=0.15, clock=(1, 4))
    match = Matcher(MiniLM(Path("data/encoder")))
    turns = (
        "Recommend only one approach with reasons.",
        "The meeting is on Tuesday.",
        "I need two or three options compared with their trade-offs.",
        "",
        "Let's discuss the schedule again.",
        "",
        "Thanks.",
        "",
    )
    for tick, text in enumerate(turns, 1):
        # Keep the raw turn, candidate, writer and randomness inside the trusted process.
        hit = match(Session("work", (text,))).get(slot)
        publication = memory.advance(hit)
        if publication is not None:
            print(f"tick={tick} v{publication.version}: {publication.instruction()}")
        cached = memory.read()
        assert all(memory.read() is cached for _ in range(100))


if __name__ == "__main__":
    main()
