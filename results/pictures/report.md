# Can one memory read a picture and draw one?

**What learned.** The [picture learner](../../binary/RESEARCH-GUIDE.md) counted ink in preset neighborhoods by style and used floating-point calculations. These results do not test discovery of interchangeable parts or the shared integer world model.

**Yes, for letters and simple sketches.** The same counts read 77.6% of new animal sketches correctly, out of ten animals, and draw new ones. A separate judge called 71% of its rabbit drawings rabbits before any were picked out, against 74% of new sketches by people.

The project owner proposed this work. It is separate from the numbered requests. Nothing here uses gradients or backpropagation. [How it works](../../binary/PICTURES.md) · [Every equation](../../binary/RESEARCH-GUIDE.md) · [Code](../../binary/picture_memory.py)

![Ten animals drawn by the model](ten-animals.png)

## Reading

| Test | Kinds | New pictures | Right | Matching to an average picture | Guessing |
|---|---:|---:|---:|---:|---:|
| **Letters**, capital and small | 26 | 4,160 | **91.2%** | 76.3% | 3.8% |
| **Animal sketches** | 10 | 10,000 | **77.6%** | 48.1% | 10% |
| **Animal photos** | 6 | 6,000 | **56.9%** | 31.3% | 16.7% |

- **Letters:** trained on 117,000 pictures from 93 font families and tested on 24 families it never saw. The most common mistake was confusing I and L. With shuffled labels it scored 3.8%.
- **Sketches:** trained on 700,000 drawings by people. Butterflies were easiest at 95%, dogs hardest at 53%. Dogs and horses were confused most.
- **Photos:** 32 × 32 color photos. The reader and painter are separate memories here.

Settings were chosen on other pictures. Each test set was then scored once, and once more with the cleaned-up published code, which gave the same scores. [Letters](letters.json) · [Sketches](sketches.json) · [Photos](photos.json)

## Every rabbit, not just the best ten

![All 80 attempts, with the ten picks outlined](rabbit-attempts.png)

The model drew 80 rabbits and picked ten by its own scores. [All 80, with dots, styles and scores](rabbit-attempts.json).

**How much comes from picking?** The memory's own opinion of its drawings proves little, so we used a separate judge. It shares nothing with the memory. It finds the 15 training sketches that overlap most with a picture and takes a vote.

| Judged as the intended animal | All attempts | The model's picks | New sketches by people |
|---|---:|---:|---:|
| Rabbit | 57 of 80 (71%) | 10 of 10 | 59 of 80 (74%) |
| All ten animals | 530 of 800 (66%) | 88 of 100 | 592 of 800 (74%) |

**Most of the structure is there before picking.** Picking removes the crumbs and tangles. The judge has a weakness: it compares with the same training sketches the memory learned from, which may favor the memory's drawings.

## Are they copies?

![Ten picks above their closest training sketch](rabbit-closest.png)

Overlap is shared ink divided by total ink, so an exact copy scores 1.

| Closest training rabbit | Middle value | Highest |
|---|---:|---:|
| All 80 attempts | 0.50 | 0.66 |
| Ten picks | 0.54 | 0.62 |
| 80 new rabbits by people | 0.51 | 0.65 |

**No.** Its drawings are about as close to the training sketches as a new person's sketches are.

## Does it know that ears belong on a head?

**Not in a way this test can show, and the design suggests not.** The memory holds 100 rabbit styles. In each, it counts where ink goes and how it continues from nearby dots. Two ears above a round face can come from the style alone. Nothing marks an ear as a part, and a cat's ears share no counts with a rabbit's. Attempts 49 and 63 show what happens when a drawing loses its way: nothing pulls it back toward a whole rabbit. Attempt 80 came out blank. Our [guide](../../binary/RESEARCH-GUIDE.md#5-where-sharing-could-start) suggests tests for this.

## Letters and photo animals

![Letters and photo animals drawn by the model](letters-and-photos.png)

Letters are its pick of 12 tries and photo animals its pick of 8 from 60. Colors are reduced to 256 to keep the file small. Horses and white dogs are recognizable. Most of the other photo animals are blurs, and its own reader recognized only 40% of its unpicked ones.

## Limits

- Counts are stored as whole numbers, but the calculations use decimals on a GPU.
- **The sketch memory is far larger than its training pictures,** about 7.4 GB of counters against 69 MB. It has not found a compact description of a rabbit.
- Sketches are small and black and white. Letter scores depend on the fonts installed on the owner's computer.
- One training run each. The rabbit was chosen because it was discussed, not at random.

Sketches come from the [Quick, Draw! dataset](https://github.com/googlecreativelab/quickdraw-dataset), made available by Google, Inc. under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We turned them black and white. Photos used for training are from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton, and none are shown here. The learned memories, fonts and datasets stay on the owner's machine.
