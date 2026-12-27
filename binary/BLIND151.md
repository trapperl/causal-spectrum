# 151 · What animal do you see?

Can the owner recognize the original large model's drawings as often as sketches by people? The [original gallery](../results/pictures/report.md) showed selected favorites. This time every generated drawing gets the same chance to appear, including blanks. The [agreed design](../desk/151.md) sets the comparison before anyone sees the cards.

## Taking the test

On the training computer, open [the local study](http://127.0.0.1:15151/) when the viewer is running. Allow about ten minutes. Choose **Start study**. Pick the animal you see, or **Can’t tell** if you don't recognize one. Click once or use the number shown next to the animal. **X** means **Can’t tell**. Each answer is final.

Each choice saves locally before the next sketch appears. **Pause & save** or close the tab at any time. Reopen the same address to continue. There is no timer. A partial session stays incomplete. After card 100 the page locks the answers, calculates the results and shows totals. Please wait until then to inspect local files or ask anyone to evaluate the drawings.

## What changes

The [original memory](picture_memory.py) learns 100 styles per animal from 70,000 human sketches each. Every dot uses counts of ink at that location given the nearby dots already drawn. The original picks one style for the whole page.

The [page map](styles151.py) adds a slower decision. After four rows and every four rows thereafter, it compares completed 4 by 4 ink counts to each style's expected counts. For the next four rows the starting style has weight 3/4 and the closest three other populated styles get 1/12 each. Every style sees the same local dots within that drawing. Combine probabilities before sharpening once with firm = 1.4. A computer-only control rotates the observed tile counts by three columns. All arms share starting styles and random numbers. Each completes its own drawing.

## How to interpret the results

- The [local session](session151.py) contains 40 original drawings, 30 human sketches and 30 map drawings, balanced within each animal. A private shuffle chooses disjoint original and map attempt indices before drawing. Rendering and answer positions are identical across sources.
- The [primary test](stats151.py) compares original minus human recognition. Can’t tell is a miss. Within each animal, condition on the total correct across the seven primary cards and enumerate the possible allocations to the two sources. Convolve across animals and count both tails by absolute percentage-point gap. Report the direction only for p ≤ 0.05. Otherwise the result is inconclusive. Wilson intervals describe each rate. This study has one viewer and can easily miss moderate differences.
- Map recognition by the owner is exploratory. The [secondary checks](audit151.py) compare the unchanged 146 judge with the owner on the same cards and compare all 800 matched draws per arm. They screen for exact matches and shifted ink overlap across the full training bank, and compare training halves with an equally sized unused bank. The sensitivity check counts overlap ≥0.50 as a miss without dropping cards. Similarity alone cannot establish copying.

## Preparing and restarting locally

Use the existing picture environment with PyTorch, CUDA, NumPy 2 and Pillow. Work from the repository root at the pinned revision. Keep the ten Quick, Draw! arrays in their existing local folder. The [preparation script](prepare151.py) lists all permutation ranges and seeds. Stop if a test fails or skips, if a replay differs or if any stage fails. Each preparation needs a fresh output directory.

~~~sh
python -B -m unittest -v binary/test_*151.py binary/test_judge146.py binary/test_overlap147.py
python -B -m binary.prepare151 --folder "$QUICKDRAW_FOLDER" --out runs/151-smoke --smoke
python -B -m binary.prepare151 --folder "$QUICKDRAW_FOLDER" --out runs/151-full
~~~

Once preparation finishes the GPU can be released. Start or restart only the [viewer](rate151.py) from that same worktree. Run a single instance per session. Use Ctrl+C to stop a foreground viewer. Restarting keeps the same order and responses.

~~~sh
python -B -m binary.rate151 status --session runs/151-full
python -B -m binary.rate151 serve --session runs/151-full --port 15151
~~~

The viewer listens only on this machine. It serves one anonymous sketch at a time. It has no file browser or answer editing route. The entire session stays under the ignored runs directory. Keep the deck, key, responses, order, images, private paths and logs there. Only the sanitized preparation receipt can be shared before completion. After the lock, the last answer creates a local aggregate summary. To rebuild it after an interruption, run the following command. It refuses incomplete sessions.

~~~sh
python -B -m binary.rate151 score --session runs/151-full
~~~
