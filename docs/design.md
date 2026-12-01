# Design

Why the system is built the way it is, and what was tried instead. How each stage works in detail:
[pipeline.md](pipeline.md).

## Principles

- **An alert only ever means "go offer help".** A person reviews every clip, and nothing in the
  system acts on its own: no accusations, no automatic calls, no lists of people. Offering help is
  good service whether or not anything was wrong, so a false alert costs a conversation, not a
  customer.
- **Behaviour only.** No face recognition, no face matching across visits, no audio. The system
  looks at what hands and bodies do near shelves.
- **Footage stays on the machine.** Video never leaves it. Only a handful of still images per clip,
  with every face blurred, are sent to the judge model, and only to providers that keep nothing.
- **Measured, not assumed.** Thresholds and design choices were checked on real store footage and
  on public shoplifting datasets, and the review app keeps measuring once the system runs.

## A funnel, not a model watching every frame

```text
every frame, every camera        a few moments per hour             a few clips per hour
pose + tracking (cheap)    →     trigger rules (cheap)        →     vision-language judge (costly)   →  a person
```

A vision-language model can't watch live cameras directly: a handful of cameras at 10 frames per
second is hundreds of images per second, and judging single frames loses the sequence that matters
(take an item, move it to the body, walk on). So a small pose model tracks everyone continuously,
simple rules pick short moments worth a look, and only those moments, as a short clip, reach the
judge. Published retail-video systems that verify alerts with a vision model use the same shape.

## Pose triggers narrow footage down; they don't judge

The trigger watches each person's keypoints: a hand reaching into the shelf area (or, on cameras
without shelf zones, an arm stretched away from the body), then within a few minutes a hand moved to
the waist or out of sight against the body.

On a public dataset of labelled shoplifting poses, these hand signals scored no better than chance at
telling theft frames from normal ones: from a ceiling camera, putting something in a bag and
handling it look alike in 2D pose. On public shoplifting video, the trigger did find the moments
around real thefts more often than chance, but only by passing on a large share of all footage. So
the trigger is tuned to catch candidates, and the decision belongs to a model that sees the images.

Details that came from watching real output:

- **Clips are tied to an action and capped**, not to how long a person is tracked: a shopkeeper
  tracked all day would otherwise make a day-long clip. One reach clip per person per minute, at
  most 30 seconds, running until 5 seconds after their last hand move.
- **The watch after a reach** catches the hand move that usually comes after the pick-up, often away
  from the shelf.
- **People who stay close are boxed too** (A, B, C), so an item passed to a companion and hidden
  by them is followed.
- **Shelf zones are drawn on an empty-store image** made from many frames: zones drawn on a single
  frame traced the shoppers in it. Rectangles didn't fit angled shelves, and automatic segmentation
  grouped products, not shelves.
- **Every dropped trigger is logged**, and random clips with no trigger go to the review queue, so
  what the trigger misses can be counted rather than guessed.

## What the judge sees

- **Wide views and close-ups together**: three wide views for context (shelf, bag, companions) and
  up to 20 close-ups of the person for hands and items, cut from the full-resolution video.
- **Sampled by time around the hand move**, 2 per second over 8 seconds and 4 per second around each
  hand move. A fixed number of frames spread over a clip left gaps longer than the moment itself.
  Moving the close-ups onto the last hand move put about 15% more of the labelled theft time in view
  across 15 public theft clips.
- **The person is boxed in green and every image is numbered**, so answers name who and which image.
  Across 15 test clips, the models never described someone other than the boxed person.

## The judge

- **A general vision-language model, not a theft classifier trained from scratch.** Video anomaly
  models trained on public datasets reach modest accuracy, and no labelled footage from real stores
  existed to train one. A general model's visual reasoning is the most capable starting point, and
  the reviewed clips become the training data for something specialised later.
- **A large hosted model rather than a small local one.** A 12-billion-parameter local model, asked
  the same questions, either flagged most ordinary clips or failed to notice the item in hand. A much
  larger open model (Nemotron 3.5 Super VL, via OpenRouter) saw the item in hand in almost every clip.
  It runs on providers with zero data retention and no fallback to others, and receives only blurred
  stills. A local model can still be plugged in (`judge/client.py`).
- **Three answers per clip, combined by vote.** At the model's recommended sampling settings a
  single answer varies from run to run, so the decision uses the share of three answers saying
  concealment ("possible" counts half) rather than one answer or its self-reported probability.
  Answers that contradict themselves count as "possible".
- **"Possible" is a real answer.** When an item vanishes at the body but the moment is hidden, the
  model can say so instead of guessing either way. Possible clips go to the review queue, not to an
  alert.
- **The answer form follows the order of reasoning**: what the person carries, how visible the
  hands are, where the item goes image by image, the most likely innocent explanation, then the
  verdict, so each answer is built from what was seen before it is decided.
- **Every alert's evidence is checked by a person.** In testing, an answer could be right about a
  clip while citing images that don't show it, so the review page shows the exact images that were
  sent next to the model's words.

## Privacy by construction

- **Two detectors for the face blur**: the pose model finds heads (also from behind or above), and a
  face detector finds faces the pose model misses, such as small faces far away. Regions are
  pixelated generously, since blurring a hand near a face is cheaper than sending a face.
- **The blur must not hide the evidence.** On low-resolution video the face detector also "finds"
  faces on bodies and shelves; finds larger than any real face, or on a person's body but off their
  head, are dropped. Wide views are also reduced to 384 pixels of detail.
- **Only judged clips are blurred and sent.** The review copy stays on the machine, unblurred, for
  the person who reviews it, and is deleted after 12 hours unless it matters.
- **The review app always asks for a password** and listens only on the machine itself; it is
  reached remotely through a private network.

## Cost and capacity

- **A daily judge budget**, with clips that have a hand move judged first, and **a daily alert cap**.
  Busy footage made a clip every 7–12 seconds per camera in testing, so without the budget the
  judge's cost would follow the crowd.
- **Live mode**: one process per camera keeps tracking without pause, keeps the last minute of frames
  in memory, and handles each clip as soon as it completes: a clip is ready 9–19 seconds after it
  ends, and an alert follows the judge's answer, about a minute after the moment in all. A segments mode (record 5-minute files, then process them) stays as a fallback.
- **10 tracked frames per second.** At 5, about a third of hand moves were missed in testing.
- **Measured capacity**: a Mac laptop with an Apple GPU kept up with 3 cameras (up to 9% of frames
  dropped, clips ready 9–19 seconds after they end); 4 cameras fell behind. More cameras need an
  NVIDIA GPU server.

## Tried and set aside

| Tried | What happened |
|---|---|
| A vision model on every frame | Far too many images per second, and single frames lose the sequence |
| Wrist-to-hip distance as a concealment signal | Folded arms scored closer to the body than a reach |
| Shelf-zone overlap as proof of reaching | In 2D, standing near a shelf looks the same as reaching into it |
| Hand-keypoint models | Worked from side-on cameras, failed from steep overhead ones |
| A model's own confidence as a filter | A face misread as a hand scored higher than a real hand |
| A step-by-step question chain (item? where? hidden?) | Missed items that were visible, so it flagged almost nothing |
| Re-identification in the tracker | More identity switches on store footage, and slower |
| One clip per tracked person | Clip length followed track length instead of the action |
| Tracking at 5 frames per second | Missed about a third of hand moves |

## What comes next

The labels reviewers give in the app are the data the system has lacked. With enough of them, the
plan is to measure alert precision and trigger misses per store, then train a model on those
reviewed clips for the decision that pose rules and a general model only approximate today.
