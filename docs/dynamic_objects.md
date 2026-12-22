# Dynamic objects: the problem and the method

[한국어](dynamic_objects.ko.md) · more measurements: [experiments.md](experiments.md)

## The problem

**An object has been moved to another place. Is what we see there the same object?**

While the camera keeps an object in view, following it is enough. The hard case is an object that was moved unseen, or met again at
another place a minute or two later. Solving it lets the map tell four changes apart.

| change | meaning | what the map must do |
|---|---|---|
| moved | the same object is at another place | keep its id, change its place |
| removed | the object is gone | clear it at once |
| added | an object never seen before | give it a new id |
| swapped | two objects changed places | both keep their own ids |

## The method

### 1. While it is in view, the tracker follows it

Masks of the last frame are paired with the masks of this one by overlap and DINOv3 similarity.

**Which object a mask belongs to** is one comparison of probabilities: how well its points lie on the object's surface, how much of that
surface it covers, and the two appearance vectors. Every mask picks the object that fits it best; when several pick the same one, the best has
it, and a further mask joins only as a part of it. If every object is less likely than a new one, it is new ([identity.md](identity.md#which-record-a-detection-belongs-to)).

### 2. Every object keeps vector pairs per viewing pose

One RADIO pass over a photo gives both a DINOv3 and a SigLIP2 vector. They are pooled inside the object's SAM 3 mask only, which makes one
pair per object and photo. For each viewing pose several photos are kept, each as a pair.

| object A | photo 1 | photo 2 | … |
|---|---|---|---|
| front | (DINOv3, SigLIP2) | (DINOv3, SigLIP2) | … |
| side | (DINOv3, SigLIP2) | (DINOv3, SigLIP2) | … |
| top | (DINOv3, SigLIP2) | … | … |

- DINOv3: shape, texture, parts. Tells things of one kind apart.
- SigLIP2: what the thing is. Tells kinds apart.

### 3. Depth tells whether the old place is empty

When the camera sees through the place where an object stood, the object has left. When another object stands there, its appearance differs
from the stored one.

### 4. Two probabilities, combined, decide "same object"

An object seen at a new place is compared with the stored pairs of every object that left its place.

1. The DINOv3 vectors give a probability that it is the same object.
2. The SigLIP2 vectors give another.
3. The two are combined.
4. If the best combined probability is high enough it is **that object**, otherwise it is a **new one**.

The probabilities come from learned variation: parts of a vector that change when one object is seen from other angles count little, parts
that differ between objects count much.

### 5. An object moves as one body

An object is one body with its own points, and one pose. Moving it changes the pose only. In the gripper it is attached to the jaws and
follows at once; the arm says which object it holds, so no appearance is needed then.

## Decisions

| old place | object seen elsewhere | result |
|---|---|---|
| empty | one with a high combined probability | moved |
| empty | none | removed |
| – | low probability against every object that left | added |
| holds an object that looks different | each found at the other's place | swapped |

## State

As of 22 December 2026. Two versions of the map are compared:

- **The object map** is the code in this repository. Every mask joins the object it fits best and stays there.
- **The regrouping map** keeps short tracks of masks and groups them into objects. The grouping can change later when new views speak
  against it, and it links what it sees leaving to what it sees arriving. Its code is **not in this repository's master yet**.

### On the benchmark

Meridian dynamic object mapping benchmark v2: a simulated office, exact depth and camera poses, the same office in two laps. Counts are
over both sequences with changes. The object map was run once, the regrouping map with four draws of
random surface points (mean).

| what changed | object map: found | wrong claims | regrouping map: found | wrong claims |
|---|---|---|---|---|
| moved | 3 of 14 | 2 | 8.8 of 14 | 1.3 |
| removed | 10 of 14 | 15 | 8.0 of 14 | 6.3 |
| added | 12 of 12 | 20 | 12 of 12 | 15.3 |
| swapped | 0 of 2 | 0 | 2 of 2 | 0 |
| changes claimed where nothing changed | – | 1 | – | 0.5 |

| score | object map | regrouping map (mean ± spread over the draws) |
|---|---|---|
| changes, F1 | 0.481 | 0.644 ± 0.013 |
| unchanged objects, F1 | 0.844 | 0.884 ± 0.004 |
| both together (harmonic mean) | 0.613 | 0.745 ± 0.010 |

Without that link the regrouping map has 0.607 ± 0.011 on changes and 0.720 ± 0.007 on both together. **The whole gain comes from one
recording, and the rule was made there.** A new scene is in preparation.

**Objects while they move** (object map, the sequence where the moves are in view): 79 % of what it marks as moving really moves, and it
marks 72 % of the moving objects. In the two sequences where nothing moves in view it marks something 6 and 12 times. The regrouping map
does not mark moving objects.

### On the real arm

SO-101 arm with a wrist camera, laboratory desk:

- In a run of four moves every object kept its id.
- Right after each release the map had the object 4, 0, 4 and 7 mm from the target.
- The desk counts as one height, the known one. A mat a few millimetres thick lies above it, so points of the mat can count as part of an
  object that lies on it.

### Part by part

| part | state |
|---|---|
| 1. DINOv3 tracker | runs; the object map decides without it, because it added nothing to surface and appearance on held-out objects |
| 1. which object a mask belongs to | in use |
| 2. pairs per viewing pose | the map keeps up to 6 pairs per object, chosen for looking different; a fixed set per pose is open |
| 3. empty place | in use |
| 3. place taken by another object | works in the regrouping map only |
| 4. combined probability | in use for masks; for objects that moved unseen the object map still asks for a DINOv3 cosine of 0.7 or more and for names that agree |
| 5. body and pose | in use |

### Open

The regrouping map misses 11 changes and makes 21 false ones in all four draws.

- **A moved object starts a new record**: a chair and three trash cans, moved in view or not. The places can count as "removed" and "added".
- **Alike objects side by side become one.** One mask covers parts of two equal computers, their records are joined, and one counts as gone.
- **Parts of large furniture stand as objects.** On the arm's desk, too, this map has more second records than the object map.
- **A removed computer, box and vase do not count as found.** The map clears the computer and the vase, but the computer's place was 0.36 m
  off, and a second record of the plant beside the vase stands in for it. The box shares one record with the binder and the box beside it.
- **The probabilities are too sure of themselves**: a picture seen again counts as new evidence.
- **Every number above comes from one simulated office.**

## Success

On both dynamic sequences of the Meridian dynamic object mapping benchmark v2: moved 7/7, removed 7/7, added 6/6, swapped 1/1; near zero
false changes where nothing changed; moving objects found while they move.
