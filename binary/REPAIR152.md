# 152 · Can a second look make a drawing easier to recognize?

In [151](../results/151-blind/report.md) the owner could name only 18 of 40 unselected model drawings, getting 14 of those 18 right. The owner proposed letting the model see the finished draft, then add and erase ink. This experiment asks whether such a revision makes the animal easier to recognize. The [reviewed design](../desk/152.md) fixes what to learn and when to stop.

## What the model learns

The original [generator](picture_memory.py) still chooses a style and draws once. For each of its 700,000 training sketches, the new [repair rule](repair152.py) learns from a deliberately damaged copy. It drops some ink, adds stray dots and removes a small square. At each position the damaged center and its neighbors are the input. The original dot supplies the answer.

For each pattern, the learner counts observations and how often the clean center had ink. When it sees a rare pattern it borrows information from the larger group. It starts with nine observed dots across all animals, specializes to the animal and then the style and location, and finally looks at thirteen dots. At each refinement it adds eight observations weighted by the previous estimate. It never searches for an individual training sketch.

Two rules learn from the same damaged pages. One sees dots in all directions up to two positions away. The other sees only earlier locations in scan order. Both update a whole page from its previous state, twice. Ink probabilities at least 2/3 add ink, those at most 1/3 erase ink, and the rest leave the dot alone.

## When to stop

[Preparation](prepare152.py) replays the original model with seed 151001. The [checks](metrics152.py) use only these old drafts and 400 previously available human drawings with artificial damage. Both tests use the second surrounding pass.

| Check | Required before any new test drawings |
|---|---|
| Activity on old drafts | At least 8 net dots changed on 400 of 800 drafts or more, and on at least 40 of 80 drafts for at least six animals |
| Repair of known damage | Fewer wrong dots in total and fewer for at least six animals |

A failed check is a completed experiment. The program saves the results, leaves seed 152001 unused and creates no session. A pass means the repair is active and fixes artificial damage. Only the new blind session can tell us whether the drawings are more recognizable to the owner.

## If the session opens

Open [the local study](http://127.0.0.1:15252/) on the training computer. Allow about 14 minutes for 140 sketches. Click the animal you see or use its number key. Choose **Can’t tell** or press **X** if unsure. Each answer saves immediately and is final. Use **Pause & save** or close the tab to take a break. Reopen the same address to continue.

The [session](session152.py) chooses seven untouched and seven revised drawings per animal before generation, from different attempts. All choices are locked before the key is read. The [primary comparison](stats152.py) is revised minus draft accuracy, counting abstentions as misses. The exact two-sided test conditions on the number correct within each animal. Report the direction at p ≤ 0.05. Otherwise call it inconclusive. The [secondary audit](audit152.py) compares the unchanged computer judge on matched attempts after each pass and measures resemblance to training and nontraining banks of equal size. It cannot decide the primary question.

## Local commands

Run from the approved worktree with the existing picture environment. Use fresh output directories. Run the [compute protocol](../COMPUTE.md) once, stopping on any failed or skipped test or integrity error. No extra packages or downloads. The GPU retains the original memory until drawing finishes. The repair tables use about 6.8 GB of local storage.

~~~sh
python -B -m unittest -v binary/test_*15[12].py binary/test_judge146.py binary/test_overlap147.py
python -B -m binary.prepare152 --folder "$QUICKDRAW_FOLDER" --out runs/152-smoke --smoke
python -B -m binary.prepare152 --folder "$QUICKDRAW_FOLDER" --out runs/152-full
~~~

Read the full run's receipt.json and development.json. The status is **stopped** or **ready**. Only **ready** permits starting the viewer. Run one instance, on loopback only. To restart it use the same worktree and session without repeating preparation.

~~~sh
python -B -m binary.rate152 status --session runs/152-full/session
python -B -m binary.rate152 serve --session runs/152-full/session --port 15252
~~~

Status reads only progress. The final answer writes summary.json in the session directory. If interrupted after the lock, the following command rebuilds it. It refuses partial sessions.

~~~sh
python -B -m binary.rate152 score --session runs/152-full/session
~~~

Only aggregate development counts and the sanitized receipt can be shared before the lock. Keep the tables, all images and private files, deck order, key, individual responses and logs on the training computer. The [151 viewer](rate151.py) shares presentation and storage code. Its existing 100-card sessions and original comparison remain separate.
