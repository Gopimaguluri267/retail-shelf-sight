"""The prompt: everything the judge model reads about a clip, and the form its answer must take.

- SYSTEM: the rules (what counts as concealment and what doesn't, how to work through the images),
  sent as the system message. No "assume normal shopping" anchor.
- build_messages: a short header for the clip, then a text label before every image; "#k" is also
  burned into each image (judge/images.py, numbered=True), so the model can cite images by number.
- Verdict: the answer form. Its fields are in the order the model should reason (context,
  visibility, the item's track, where it ended, the innocent explanation, evidence, verdict), so
  each field builds on the last. "possible_concealment" covers an item that vanished at the body
  while the moment itself was hidden, instead of forcing a guess.

How several answers are combined into a route lives in verdict.py.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

STORE = "a store"  # how the store is described to the model; set judge.store_description in the config to be specific

SYSTEM = """You review short clips from one security camera in {store}.

A motion filter picked this clip because a person reached into a shelf, and in some clips then moved a hand toward their own body. Most clips it picks are innocent look-alikes; a few are real concealment. A staff member makes the final decision from your answer, so an honest "possible" is more useful than a confident guess in either direction.

THE PEOPLE
The person in the green box set off this clip. People who stayed close to them are boxed too, in other colours and labelled A, B or C. Follow the store item, whoever holds it: concealment by any boxed person counts, including an item passed from one boxed person to another and then hidden. Faces are blurred on purpose. Everyone unboxed is background.

WHAT COUNTS AS CONCEALMENT
The person takes a store item and puts it where a paying customer would not: their own bag or backpack, a pocket, waistband, sleeve, under clothing, or hidden in a pram or stroller.

WHAT DOES NOT COUNT
- Picking up, reading, comparing or putting back an item.
- Using a tester (spraying perfume, trying a lipstick on the hand) and putting it back.
- Holding an item in plain view, including while walking away.
- Putting an item in a store basket or trolley.
- Moving their own phone, wallet, keys, glasses or tissues into or out of a pocket or bag, with no store item involved.
- Adjusting their own bag or clothes with empty hands.
- Staff restocking, facing or tidying shelves.

HOW TO WORK - do this in your reasoning before you answer
1. Wide views: find the shelf, the boxed people, and what each is carrying (own bag, backpack, pram, store basket).
2. Close-ups, in order: for each image note where both hands are and whether a store item is in a hand.
3. Follow the item: in which image is it first in hand, and in which image is it last seen, and where?
4. If the item vanishes, decide whether you saw it go into one of the places listed under concealment, or whether it only left view (the person turned, a hand was blocked, it left the crop).
5. State the most likely innocent explanation for these same images, and check whether the images rule it out.
6. Only then decide the verdict.

VISIBILITY
If the hands or item are blocked or unclear at the key moment, say so in hand_visibility. Do not call it concealment on a guess. Do not call it no_concealment either when a store item was in hand and then disappeared at the body or a bag: that is possible_concealment.

Describe items generically by size and shape ("small box", "tube", "bottle"), never by brand or product type.

Answer only with the JSON object. Fill the fields in order; later fields must agree with earlier ones."""


# How each kind of clip is described in the header.
EVENT_DESCRIPTION = {
    "reach": "starting just before they reached into a shelf",
    "watch": "starting just before their hand moved toward their own body, shortly after they had reached into a shelf",
    "sequence": "around the moment their hand moved toward their own body, after they had reached out with an arm",
    "audit": "picked at random, not by any trigger",  # audit windows: reviewed by people, never judged
}


def user_header(n_context: int, n_closeups: int, kind: str) -> str:
    first_close, last_close = n_context + 1, n_context + n_closeups
    return (
        f"Images 1 to {n_context} are wide views of the whole scene across the event, for context.\n"
        f"Images {first_close} to {last_close} are close-ups of the boxed people, in time order, "
        f"closer together around hand moves (each label gives the time), {EVENT_DESCRIPTION[kind]}.\n"
        "Each image is labelled just before it."
    )


def build_messages(inputs: dict, kind: str, store: str = STORE) -> list[dict]:
    """System rules, then the clip header and a text label before every image. `inputs` is what
    judge.images.write_images returned."""
    parts = [{"text": user_header(inputs["n_context"], inputs["n_closeups"], kind)}]
    for k, (path, t) in enumerate(zip(inputs["images"], inputs["times"], strict=True), start=1):
        parts.append({"text": f"Image {k} ({'wide view' if k <= inputs['n_context'] else 'close-up'}, t={t:.1f}s)"})
        parts.append({"image": path})
    return [{"role": "system", "content": SYSTEM.replace("{store}", store)}, {"role": "user", "parts": parts}]


# Answer schema. Field ORDER is the step-by-step order: context -> visibility -> item track ->
# where it ended -> innocent explanation -> evidence -> verdict -> probability.
# With reasoning on, the thinking happens before the JSON anyway; the order still matters because
# (a) each field is generated conditioned on the ones before it, and (b) Gemma or any model run
# with reasoning off gets its only chain of thought from this order.

Location = Literal[
    "on_shelf",
    "in_hand",
    "at_body",
    "store_basket_or_trolley",
    "own_bag",
    "pocket_or_clothing",
    "pram",
    "with_other_boxed_person",
    "out_of_view",
]


class TrackPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")  # strict JSON-schema mode needs additionalProperties: false
    image: int = Field(description="Image number where the item's location changed or was last confirmed.")
    item_location: Location = Field(description="Where the store item is in this image.")


class Verdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    carrying: list[Literal["nothing", "own_bag", "backpack", "pram", "store_basket", "trolley"]] = Field(
        description="What the boxed person is carrying or pushing, from the wide views."
    )
    hand_visibility: Literal["clear", "partly_blocked", "mostly_blocked"] = Field(
        description="How well you can see the hands and item at the key moment."
    )
    item_picked_up: bool = Field(description="Did the boxed person take a store item off a shelf or display?")
    item_track: list[TrackPoint] = Field(
        max_length=8,
        description="Only the images where the item's location changes, plus the last image it is seen in. "
        "Empty if no item was picked up.",
    )
    item_description: str = Field(description="Generic size and shape only, e.g. 'small box'. 'none' if no item.")
    item_destination: Literal[
        "no_item",
        "still_in_hand",
        "returned_to_shelf",
        "store_basket_or_trolley",
        "own_bag",
        "pocket_or_clothing",
        "pram",
        "handed_to_another_person",
        "disappeared_at_body_unclear",
        "left_view",
    ] = Field(
        description="Where the item was the last time you could see it. "
        "'disappeared_at_body_unclear' = it vanished at the body or a bag but the moment was hidden. "
        "'left_view' = the person or item left the crop with the item still visible before that. "
        "'handed_to_another_person' = last seen passing to someone else; say who in the evidence."
    )
    innocent_explanation: str = Field(
        description="The most likely innocent explanation for these images, and whether the images rule it out."
    )
    evidence: str = Field(
        description="One or two sentences naming the image numbers that show the key moment and what they show."
    )
    verdict: Literal["concealment", "possible_concealment", "no_concealment"] = Field(
        description="concealment: a store item is seen going into a boxed person's own bag, pocket, clothing or pram and is not seen again. "
        "possible_concealment: a store item was in hand and then disappeared at the body or a bag, but the moment "
        "is not clearly visible, or it is unclear whether the item was the store's. "
        "no_concealment: the item is accounted for (shelf, basket, still in hand) or no store item was taken."
    )
    concealment_probability: float = Field(
        ge=0.0, le=1.0, description="Your probability that concealment happened. Must agree with the verdict."
    )


def strict_schema(model: type[BaseModel]) -> dict:
    """The model's JSON schema with $defs/$ref inlined and maxItems removed, for strict engines that
    support neither. The 8-point cap on item_track is still enforced when the answer is parsed."""
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k != "maxItems"}
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node

    return walk(schema)
