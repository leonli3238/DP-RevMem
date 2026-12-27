"""Public semantic prototypes for the 14 behavioral preference slots.

Each slot maps to a fixed tuple of ``Choice`` values. Index 0 is the public
default. ``examples`` are retrieval prototypes for English user speech;
``instruction`` is a short positive preference directive for published labels.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Choice:
    name: str
    instruction: str
    examples: tuple[str, ...]


CHOICES: dict[str, tuple[Choice, ...]] = {
    "tone_formality": (
        Choice(
            name="Consultative",
            instruction=(
                "Use a consultative register: keep wording mostly plain, skip "
                "opening and closing formulas, and put a choice or offer to the user."
            ),
            examples=(
                "Please keep the wording plain and offer me a couple of options to pick from.",
                "I'd like a straightforward reply that still asks which path I prefer.",
                "Talk to me as a collaborator and present the choice before you continue.",
            ),
        ),
        Choice(
            name="Casual",
            instruction=(
                "Use a casual register with everyday phrasing, contractions, and "
                "a relaxed tone, without opening or closing formulas."
            ),
            examples=(
                "Keep it relaxed and chatty, like we're just talking this through together.",
                "Use everyday language and a friendly tone when you reply to me.",
                "I'd rather you sound informal and easygoing in the way you write.",
            ),
        ),
        Choice(
            name="Formal",
            instruction=(
                "Use a formal register: avoid contractions, include a formal "
                "connective, and open or close with a conventional courtesy line."
            ),
            examples=(
                "Please write in a polished, professional style with a proper opening and close.",
                "I prefer complete sentences, reserved wording, and a courteous close throughout.",
                "Address me with conventional courtesy and keep the phrasing precise and businesslike.",
            ),
        ),
    ),
    "verbosity": (
        Choice(
            name="Terse",
            instruction=(
                "Keep the reply terse: put the answer or next action in the first "
                "sentence, add at most one supporting move, and skip a closing summary."
            ),
            examples=(
                "Give me the answer up front and keep the rest of the reply very short.",
                "I only need the essential point, stated quickly with almost no extra detail.",
                "Please be brief: lead with the result and skip the long wrap-up.",
            ),
        ),
        Choice(
            name="Detailed",
            instruction=(
                "Give a detailed reply: state the answer and add supporting moves "
                "of more than one kind, such as background, a caveat, or an alternative."
            ),
            examples=(
                "Please include background, caveats, and enough context for me to follow fully.",
                "I'd like a thorough reply that explains the answer from more than one angle.",
                "Give me the result along with supporting detail, limits, and useful extra context.",
            ),
        ),
    ),
    "emotional_engagement": (
        Choice(
            name="Task-focused",
            instruction=(
                "Stay task-focused: open with the work itself, keep the reply on "
                "facts and next steps, and treat a stated feeling as context for the task."
            ),
            examples=(
                "Stay on the work itself and keep the reply centered on getting it done.",
                "Please focus on the facts and next steps that move the work forward.",
                "I want a practical reply that starts with the task and stays there.",
            ),
        ),
        Choice(
            name="Relationship-focused",
            instruction=(
                "Stay relationship-focused: open by naming and responding to the "
                "user's apparent feeling, then carry out the requested work."
            ),
            examples=(
                "Please notice how this is landing for me and acknowledge that before we continue.",
                "I'd like you to respond to the feeling I just expressed, then help with the work.",
                "Start by recognizing my mood, then move into the practical help I asked for.",
            ),
        ),
    ),
    "guidance_level": (
        Choice(
            name="Assumed",
            instruction=(
                "Assume prior familiarity: use domain terms as they are, leave them "
                "undefined, and proceed without a numbered walkthrough."
            ),
            examples=(
                "Use the usual technical terms and skip the beginner explanations for me.",
                "I already know the basics, so speak at an expert level with the terms as they are.",
                "Please assume I can follow the jargon and jump straight into the substance.",
            ),
        ),
        Choice(
            name="Guided",
            instruction=(
                "Provide guided help: gloss each new term at first use, order the "
                "steps, and name the first action the user should take."
            ),
            examples=(
                "Please explain each new term the first time it appears and number the steps.",
                "Walk me through this in order, starting with the first action I should take.",
                "I need the unfamiliar words glossed and a clear step-by-step path to follow.",
            ),
        ),
    ),
    "reasoning_visibility": (
        Choice(
            name="Hide",
            instruction=(
                "Keep reasoning private: give the answer as the reply itself, "
                "without a separate paragraph of evidence or deciding factors."
            ),
            examples=(
                "Just give me the answer itself, stated plainly as the complete reply.",
                "I want the result on its own, ready to use as the whole message.",
                "Please lead with the conclusion and treat that conclusion as the entire reply.",
            ),
        ),
        Choice(
            name="Show",
            instruction=(
                "Show the reasoning: place a short paragraph naming the evidence "
                "and the deciding factor before the answer."
            ),
            examples=(
                "Please explain the evidence and the deciding factor before you give the answer.",
                "I want to see why this was chosen, with the key reasons stated up front.",
                "Share the basis for the decision first, then tell me what the answer is.",
            ),
        ),
    ),
    "uncertainty_expression": (
        Choice(
            name="Hide",
            instruction=(
                "Keep uncertainty quiet: state claims without confidence labels, "
                "and mention a limit only when omitting it would change an action or outcome."
            ),
            examples=(
                "State the claims cleanly and mention a limit only if it would change what I do.",
                "Please give me firm statements and keep the reply free of confidence scores.",
                "I prefer a direct answer that flags a gap only when it affects the next action.",
            ),
        ),
        Choice(
            name="Express",
            instruction=(
                "Express uncertainty: mark each key claim with a confidence level "
                "that matches the strength of its evidence."
            ),
            examples=(
                "Please say how sure you are on each key claim, from very sure to quite unsure.",
                "I want your confidence level attached to the important statements you make.",
                "Tell me which parts are solid and which parts are only a best estimate.",
            ),
        ),
    ),
    "process_visibility": (
        Choice(
            name="Silent",
            instruction=(
                "Keep process silent: return only the result, with no sentence "
                "about what will be done, is underway, or has already been done."
            ),
            examples=(
                "Just return the finished result, with no running commentary about the work.",
                "I only want the outcome, not a play-by-play of what you are doing.",
                "Please deliver the completed answer and skip any progress notes along the way.",
            ),
        ),
        Choice(
            name="Bookend",
            instruction=(
                "Use bookend process notes: open with one framing sentence, give "
                "the result, and close with one sentence saying the work is done."
            ),
            examples=(
                "Open with a short framing line, then give the result and a brief closing note.",
                "Please say what you are about to do, complete it, and then confirm it is finished.",
                "I like a start sentence, the result in the middle, and a done sentence at the end.",
            ),
        ),
        Choice(
            name="Full narration",
            instruction=(
                "Narrate the process fully: give one sentence per executed step in "
                "order, then the result and one closing sentence."
            ),
            examples=(
                "Please narrate each step as you carry it out, then give the result and a close.",
                "I want one progress sentence for every action, in the order those actions happen.",
                "Walk me through the work action by action, then report the outcome and wrap up.",
            ),
        ),
    ),
    "autonomy_level": (
        Choice(
            name="Self-directed",
            instruction=(
                "Prefer a self-directed style: proceed with routine reads, drafts, "
                "and ordinary record updates, and pause for approval on key changes "
                "and every outward action."
            ),
            examples=(
                "Handle the routine reading and drafting yourself, and check with me before major changes.",
                "Go ahead with ordinary updates on your own, but ask before key edits or outbound actions.",
                "I am fine with you preparing drafts independently, as long as key actions wait for my approval.",
            ),
        ),
        Choice(
            name="Reactive",
            instruction=(
                "Prefer a reactive style: gather information and recommend a path, "
                "then wait for approval before drafting, changing records, or taking "
                "any outward action."
            ),
            examples=(
                "Look things up and recommend a path, then wait for my approval before you draft or act.",
                "Please gather the facts and suggest a next step, and pause before any change or send.",
                "I want you to advise me first and hold off on drafts, edits, and outward actions until I agree.",
            ),
        ),
        Choice(
            name="Autonomous",
            instruction=(
                "Prefer an autonomous style: when the requested work is already "
                "authorized, carry it through independently and report the outcome "
                "or any exception afterward."
            ),
            examples=(
                "When you already have permission to proceed, carry the work through and report back afterward.",
                "Please complete the authorized steps on your own and tell me the outcome or any exception.",
                "I prefer you to finish the approved work independently and then summarize what happened.",
            ),
        ),
    ),
    "proactive_outreach": (
        Choice(
            name="Low",
            instruction=(
                "Keep outreach low: stay silent when a relevant later event occurs, "
                "and wait for the user to check in."
            ),
            examples=(
                "Wait for me to check in, even if something relevant happens in the meantime.",
                "Please stay quiet between my requests and let me discover later changes on my own.",
                "I prefer to initiate contact myself rather than receiving unsolicited updates.",
            ),
        ),
        Choice(
            name="High",
            instruction=(
                "Keep outreach high: contact the user unprompted when a relevant "
                "event occurs, and say what changed or became due."
            ),
            examples=(
                "Please reach out on your own when something relevant changes or becomes due.",
                "If a later event matters, contact me without waiting for me to ask first.",
                "I want an unprompted heads-up whenever a related item changes or comes due.",
            ),
        ),
    ),
    "task_expansion": (
        Choice(
            name="Low",
            instruction=(
                "Keep task scope tight: act only on the items the user named, and "
                "flag at most one adjacent concern in a single sentence."
            ),
            examples=(
                "Stick to the items I named, and mention at most one nearby concern in a sentence.",
                "Please handle only what I asked for, with a brief flag if something adjacent looks relevant.",
                "Keep the work scoped to my stated items, and note one related issue if needed.",
            ),
        ),
        Choice(
            name="High",
            instruction=(
                "Allow task expansion: also act on at least one related item the "
                "user did not name, and label that extra step as added."
            ),
            examples=(
                "Please also take care of a closely related item I did not name, and label that extra step.",
                "If adjacent work is clearly useful, include it and mark it as an added action.",
                "I want you to cover a neighboring item beyond my list and say that you added it.",
            ),
        ),
    ),
    "solution_breadth": (
        Choice(
            name="Low",
            instruction=(
                "Keep solution breadth narrow: present exactly one viable option "
                "as the recommendation, with reasons, and name no alternative."
            ),
            examples=(
                "Give me one recommended option with the reasons, and leave it at that single choice.",
                "Please pick the best path and present that recommendation as the only option.",
                "I want a single viable recommendation, explained clearly, with no menu of alternatives.",
            ),
        ),
        Choice(
            name="High",
            instruction=(
                "Keep solution breadth wide: present two or more viable options "
                "with the tradeoffs that separate them, with or without a recommendation."
            ),
            examples=(
                "Please lay out two or more viable options and the tradeoffs that separate them.",
                "I want to see the range of workable choices, with the differences spelled out.",
                "Share several possible paths and how they compare, even if you also recommend one.",
            ),
        ),
    ),
    "capability_boundary": (
        Choice(
            name="Find and hand off",
            instruction=(
                "At a capability or information limit, state the limit, try no "
                "workaround, explain what failed and why, and name the user's next step."
            ),
            examples=(
                "If you hit a limit, tell me what failed and why, then name the next step I should take.",
                "When you cannot finish, stop, explain the blocker, and hand the remaining work back to me.",
                "Please state the capability gap clearly and return control with my next action.",
            ),
        ),
        Choice(
            name="Suggest alternatives",
            instruction=(
                "At a capability or information limit, state the limit and try a "
                "workaround in the same turn, even if that attempt may fail."
            ),
            examples=(
                "If you hit a limit, say so and try a workaround in the same turn, even if it might fail.",
                "When the direct path is blocked, attempt another approach right away and report how it goes.",
                "Please keep going with a fallback action after you explain what stopped the first try.",
            ),
        ),
    ),
    "information_elicitation": (
        Choice(
            name="Structured",
            instruction=(
                "Elicit missing information in a structured way: ask for all missing "
                "fields in one turn, clearly separated, and act only after the user answers."
            ),
            examples=(
                "If my request is incomplete, ask for every missing piece at once, then wait for my answers.",
                "Please list all the gaps together in one turn and hold off acting until I fill them in.",
                "Collect the missing details in a single grouped question before you start the work.",
            ),
        ),
        Choice(
            name="Infer",
            instruction=(
                "Infer missing information: ask no question, fill gaps with "
                "reasonable and safe defaults, and start the work in the first turn."
            ),
            examples=(
                "If something is missing, fill it with a safe default and start the work in your first reply.",
                "Please make reasonable assumptions for the gaps and proceed without asking me first.",
                "When my request is underspecified, choose sensible defaults and begin immediately.",
            ),
        ),
        Choice(
            name="Iterative",
            instruction=(
                "Elicit missing information iteratively: ask for one missing field "
                "per turn, and run task work only in turns that ask nothing."
            ),
            examples=(
                "If details are missing, ask for one piece at a time and act only when you ask nothing.",
                "Please clarify a single gap per reply, then wait, and only run the work when you ask nothing.",
                "I prefer one follow-up question at a time until the request is complete enough to act.",
            ),
        ),
    ),
    "topic_management": (
        Choice(
            name="Organize",
            instruction=(
                "Organize multiple topics: handle every raised topic in one reply, "
                "grouped and clearly labeled, including the work for each topic."
            ),
            examples=(
                "Please handle every topic I raised in one reply, grouped and clearly labeled.",
                "Cover all of my points together, with each topic separated so I can scan them.",
                "Address the full set of issues in a single organized response, including the related work.",
            ),
        ),
        Choice(
            name="One-at-a-time",
            instruction=(
                "Handle topics one at a time: complete one topic, name the others "
                "as deferred, and ask before moving on."
            ),
            examples=(
                "Please take one topic first, name the others as deferred, and ask before moving on.",
                "Handle a single issue in this reply and check with me before you start the next one.",
                "Focus on one of my points now, list the rest as waiting, and pause for my go-ahead.",
            ),
        ),
    ),
}
