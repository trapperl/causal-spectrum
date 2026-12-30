"""No encoder, labels or private data."""
import numpy as np
from compare import evaluate


class Synthetic:
    def read(self, j):
        return (np.zeros((64, 32, 32, 3), np.uint8), np.zeros((64, 1000), np.int16),
                np.ones(256, np.int64)*(j % 2))


def predict(batch, mode):
    n = len(batch[0])
    y = np.zeros((n, 3, 128))
    y[::2, :, 0] = y[1::2, :, 1] = 1
    p = y.copy()
    p[:, 1] = y[::-1, 1]
    return dict(pred=p, target=y, carry=np.ones((n, 2, 128)))


if __name__ == '__main__':
    for start, stop in [(0, 61), (5, 24), (1200, 1600)]:
        r = evaluate(Synthetic(), start, stop, predict)
        assert r['records'] == stop-start
        assert r['caption_records'] == stop//2 - start//2
        assert r['image_match'] == 1 and r['sound_match'] == 0
        assert r['sound_carry'] == r['image_carry'] == .5
        assert r['image_loss'] == r['caption_loss'] == 0 and r['sound_loss'] == 1
    print('plain loss, within-recording assignments and carry passed')
