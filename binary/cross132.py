"""132. Cross seven board designers with seven decoders, plus five parity controls."""
import numpy as np

import assess132 as audit
import bridge131
import forest130
import motion129 as motion
import read130
import study130
import table130
import world129 as world


MODELS = 5
DESIGNS = MODELS+2
# Every row of the square shares exactly one reply. The final five questions
# are parity controls, each completed by the same model that designed it.
ORDER = tuple(i for i in range(DESIGNS) for _ in range(DESIGNS)) + tuple(
    DESIGNS+i for i in range(MODELS))


def _prediction(predict, i, known, positive):
    p, hard = predict(i, known, positive)
    if (p.shape != known.shape or p.dtype != np.float32 or not ((p >= 0) & (p <= 1)).all()
            or hard.shape != known.shape or hard.dtype != np.bool_
            or not np.array_equal(p[known], positive[known])
            or not np.array_equal(hard[known], positive[known])):
        raise ValueError('Invalid prediction or unclamped evidence')
    return p, hard


def _utility(p):
    return table130.utility(np.rint(p*table130.Q).astype(np.int64))


def choose(known, positive, table, predict):
    """Freeze all twelve choices using only the initial evidence."""
    priors = [_prediction(predict, i, known, positive)[0] for i in range(MODELS)]
    # Average the original probabilities before rounding or computing uncertainty.
    utilities = [_utility(p) for p in priors]
    utilities.append(table130.utility(table130.infer(known, positive, table)[0]))
    utilities.append(_utility(np.mean(priors, axis=0, dtype=np.float64)))
    eligible = ~known
    questions = [forest130.design(eligible, w) for w in utilities]
    questions.extend(forest130.design(eligible, w, 'parity') for w in utilities[:MODELS])
    commands, boards, scores = (np.stack(col, axis=1) for col in zip(*questions, strict=True))
    placed = motion.observed_np(boards, commands)
    lines = np.where(commands[..., None, None], boards.swapaxes(-1, -2), boards)
    fixed = lines[:, DESIGNS:, :, ::2].sum(-1)
    if ((placed & known[:, None]).any() or not read130.legal(lines).all()
            or not (placed.sum((2, 3, 4)) == world.GRAINS).all()
            or not ((fixed == 0) | (fixed == read130.PER_LINE)).all()):
        raise ValueError('Invalid question or evidence budget')
    weights = np.stack(utilities+utilities[:MODELS], axis=1)
    if (not np.array_equal(scores, (placed*weights).sum((2, 3, 4)))
            or (scores[:, :MODELS] < scores[:, DESIGNS:]).any()):
        raise ValueError('Inconsistent placement score')
    return bridge131.Plans(commands, boards)


def complete(known, positive, table, predict, plans, replies):
    """Complete the seven forest rows in chooser order, then the parity controls."""
    added, readings = study130.observe(plans.boards, replies, plans.commands)
    k, x = known[:, None] | added, positive[:, None] | readings
    table_maps = table130.infer(k[:, :DESIGNS], x[:, :DESIGNS], table)[0] >= table130.Q//2
    maps = []
    for j in range(DESIGNS):
        outputs = [_prediction(predict, i, k[:, j], x[:, j]) for i in range(MODELS)]
        probabilities, hard = zip(*outputs, strict=True)
        maps.extend(hard)  # Preserve logit thresholding even if sigmoid rounded to 0.5.
        maps.append(table_maps[:, j])
        maps.append(np.mean(probabilities, axis=0, dtype=np.float64) >= .5)
    for i in range(MODELS):
        j = DESIGNS+i
        maps.append(_prediction(predict, i, k[:, j], x[:, j])[1])
    result = np.stack(maps, axis=1)
    if not np.array_equal(result & k[:, ORDER], x[:, ORDER]):
        raise ValueError('Lost a certified direction')
    return result, added, readings


def evaluate(e, table, predict, digest=None):
    """Only the environment and scorer can consult truth and the private future."""
    known, positive = study130.calibration(e)
    plans = choose(known, positive, table, predict)
    replies = motion.step_np(plans.boards, e.labels[:, None], plans.commands)
    maps, added, readings = complete(known, positive, table, predict, plans, replies)
    if not np.array_equal(readings, added & e.labels[:, None]):
        raise ValueError('False reading')
    row = bridge131.score(e, maps)
    # Link overlap includes the command axis. Opposite commands share no readings.
    neural = added[:, :MODELS]
    row.update(new_links=added.sum((2, 3, 4))[:, ORDER], command=plans.commands[:, ORDER],
               overlap=(neural[:, :, None] & neural[:, None]).sum((3, 4, 5)))
    if row['errors'].shape != (len(known), len(audit.ARMS)):
        raise ValueError('Missing cross or parity scores')
    if digest is not None:
        bridge131._hash(digest, e.labels, known, positive, plans.commands, plans.boards,
                        replies, maps, e.start, e.commands, *(row[key] for key in sorted(row)))
    return row
