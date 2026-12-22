# Dynamic objects: the problem and the method

[한국어](dynamic_objects.ko.md) · measured results: [experiments.md](experiments.md)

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

| part | state |
|---|---|
| 1. DINOv3 tracker | runs; the map decides without it, because it added nothing to surface and appearance on held-out objects |
| 1. which object a mask belongs to | in use |
| 2. pairs per viewing pose | being built; today the map keeps up to 6 pairs per object, chosen for looking different |
| 3. empty place | in use; the immediate rule for a moving camera is being built |
| 3. place taken by another object | being built |
| 4. combined probability | being built; today each vector must pass its own threshold |
| 5. body and pose | being built |

## Success

On both dynamic sequences of the Meridian dynamic object mapping benchmark v2: moved 7/7, removed 7/7, added 6/6, swapped 1/1; near zero
false changes where nothing changed; moving objects found while they move.
