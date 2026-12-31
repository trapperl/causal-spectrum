"""Original public prompt stems. The two sampled token tapes stay private."""
import numpy as np

STEMS = (
    "A child opened the wooden box and discovered a small",
    "Before the first train arrived at the station, the conductor",
    "Changing the order of these two operations can affect the result",
    "Despite the unusually warm weather, the water in the lake",
    "Every path through this forest eventually reaches a clearing near",
    "Five friends agreed to divide the cost of their trip equally",
    "Given a sequence of integers, write a function that returns",
    "How can we tell whether a distant star has planets",
    "Inside the library the only sound was the soft tapping of",
    "Japan has several different regional styles of cooking and each",
    "Keeping the same amount of flour, add enough water to",
    "Light from the setting sun passed through the window and",
    "Most birds that spend the winter in this part of the country",
    "Neither of the proposed explanations accounts for the fact that",
    "One reason the bridge took so long to finish was that",
    "Please translate the following short greeting into French and explain",
)
UNSEEN = (
    "Rain began to fall just as the last boat reached",
    "Suppose two different routes between the same cities have equal",
    "The simplest way to draw a circle using only a piece",
    "Under a microscope the surface of the leaf looks like",
    "Visitors who arrive in the early morning can often see",
    "When the orchestra finished playing, the audience remained silent for",
    "Yesterday my neighbor asked me to help repair an old",
    "Zero is the only number that can be added to",
    "During our second expedition we found a very different kind",
    "Explain why a metal spoon feels colder than a wooden",
    "For each word in the sentence, find the first letter",
    "Growing vegetables in small containers requires careful attention to the",
    "Here are three ways to remember the difference between these",
    "If the calendar starts on a Monday and each week",
    "Long before people could record sound they learned how to",
    "Many small islands in this region depend on a regular",
)
GENERATION = "Beyond the last house on the narrow street there was"
CAL, HOLD = 17701, 17702
STEPS, START, DRAWS, GENERATE = 16, 8, 2, 8


def prompts(tokenizer, stems):
    rows = [tokenizer.encode(s, add_special_tokens=False)[:START] for s in stems]
    if any(len(row) != START for row in rows) or len(set(map(tuple, rows))) != len(rows):
        raise ValueError("short or duplicate prompt")
    return np.repeat(np.asarray(rows, dtype=np.int64), DRAWS, axis=0)


def disjoint(a, b):
    if set(map(tuple, a[:, :START])).intersection(map(tuple, b[:, :START])):
        raise ValueError("overlapping histories")


def sample(model, start, seed, save, previous=None, steps=STEPS):
    """An independent stream per step makes an intentional pause reproducible."""
    ids = start.copy() if previous is None else np.asarray(previous, dtype=np.int64)
    if (ids.ndim != 2 or not np.array_equal(ids[:, :start.shape[1]], start)
            or ids.shape[1] > start.shape[1] + steps):
        raise ValueError("wrong tape cursor")
    for step in range(ids.shape[1] - start.shape[1], steps):
        logits = model.predict(ids).astype(np.float64)
        logits -= logits.max(1, keepdims=True)
        np.exp(logits, out=logits)
        logits /= logits.sum(1, keepdims=True)
        rng = np.random.default_rng([seed, step])
        nxt = [rng.choice(len(row), p=row) for row in logits]
        ids = np.column_stack([ids, nxt])
        save(ids)
    return ids


def layouts(ids):
    # Evaluate the same causal predictions at different GEMM/attention
    # lengths. Even pads are the independent reference, odd pads the looks.
    return [ids] + [np.pad(ids, ((0, 0), (0, n))) for n in (*range(2, 17, 2), *range(1, 16, 2))]


def greedy(model, start, steps=GENERATE):
    ids = start.copy()
    for _ in range(steps):
        ids = np.column_stack((ids, model.predict(ids).argmax(1)))
    return ids[:, start.shape[1]:]
