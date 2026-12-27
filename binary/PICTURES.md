# Read a picture and draw one from the same counts

[Sketches and letters](picture_memory.py) · [Photos](animal_memory.py) · [Letter pictures](letters_data.py) · [Results](../results/pictures/report.md) · [Full guide](RESEARCH-GUIDE.md)

## Letters and sketches, one memory

Pictures are 28 × 28 dots, each inked or blank.

1. **Sort into styles.** Within each kind, such as rabbit, group the training pictures into styles by which dots tend to be inked. We used 16 styles per letter shape and 100 per animal.
2. **Count.** Go through each picture in reading order. For each style *s*, dot position *p* and pattern *c* of already drawn dots nearby, count how often the dot was seen, N(s,p,c), and how often it was inked, K(s,p,c). Do this five times, with *c* covering the nearest 0, 2, 4, 7 and 10 dots.
3. **Blend.** Start from a 20% chance of ink and work from the shortest pattern to the longest. At each step, with a fixed trust value *t*,

~~~text
chance = (K + t × previous chance) / (N + t)
~~~

A long pattern that has rarely been seen barely changes the answer. One seen often dominates it.

**Reading** multiplies the chances of all 784 dots for every style, and adds up the styles of each kind. The kind that best explains the picture wins. **Drawing** picks a style, then draws dot by dot with the same chances. It can also read its own attempts and keep the ones it recognizes best.

So reading and drawing share every count. They are two uses of one estimate of how likely a picture is, given its kind.

## Photos, two memories

Small color photos are read by counting which of 4,000 kinds of patch appear in which ninth of the picture. They are drawn by a separate memory of larger patches, counted by place and by which patches sit side by side.

## What this does not do yet

- **There is no idea of a part.** A rabbit's ears exist only as "ink tends to be here, in this rabbit style". Nothing connects them to a cat's ears, and no count is shared between animals.
- **Place is fixed.** The same shape moved across the picture uses different counts.
- **Only nearby dots are remembered** while drawing. The style is the only thing holding the whole shape together, which is probably why some outlines do not close.
- **It is not integer-only.** What is stored are whole-number counts. Sorting into styles, blending chances and comparing kinds use decimals on a GPU. The photo version also uses averages and a statistical rescaling of patches. There are no gradients.

## A way to test for shared parts

Contextual equivalence could apply here directly. Two local patterns are candidates for the same part if the counts of what surrounds them agree within a stated tolerance, whichever animal they came from. A fair test would learn parts from nine animals, then ask whether they reduce the number of sketches needed to learn the tenth, against the same learner without shared parts and one with parts assigned at random.
