# 151 · The blind study is ready

**The 100 cards are prepared and the local viewer is running.** The owner has not started: 0 of 100 answers are recorded. There are no recognition results yet, and none will be read or published before all 100 answers are locked.

This is the preparation step of the [blind recognition study](../../binary/BLIND151.md), run once at `e66e59bbca8b86b14a1b11bf369e1d3d22ea2595` with no retries or changes.

## Checks

| Check | Result |
|---|---|
| Tests | 34 of 34 passed, none skipped |
| Small trial | Passed |
| Original drawings match `Memory.draw` exactly | Yes |
| Map with zero mixing matches the original exactly | Yes |
| First four rows match across all methods | Yes |
| Cards in the session | 100 |
| Answers recorded | 0 of 100, not locked |
| Landing page | Opens from both Linux and Windows on the training computer |

## Cost

| | Small trial | Full preparation |
|---|---:|---:|
| Time | 3.6 s | 100.8 s |
| Peak GPU memory | 0.7 GB | 10.9 GB |
| Peak host memory | 1.2 GB | 2.5 GB |

The whole command, including tests, took 1 minute 50 seconds. Versions: Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 2.2.6, Pillow 13.0.0, on an RTX 4090.

## Taking the test

On the training computer, open <http://127.0.0.1:15151/>. The page is not reachable from other devices. Pausing or closing the tab keeps the saved answers.

If the page does not load, for example after a restart, run this from the preserved worktree. It does not repeat the preparation.

~~~sh
python -B -m binary.rate151 serve --session runs/151-full --port 15151
~~~

## Privacy

During this step nobody opened the answer key, viewed a drawing, started the session or submitted an answer. The preparation did compute the computer judge's predictions, and they are stored unread with the key. The cards, key, answers and logs stay on the training computer.
