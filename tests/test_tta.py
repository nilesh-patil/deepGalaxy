"""The 8 symmetries of an image and the average over them."""

import numpy as np
from PIL import Image

from cnn import harness


def picture(n=6):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 255, size=(n, n, 3), dtype=np.uint8))


def test_the_eight_symmetries_are_the_dihedral_group():
    image = picture()
    views = [np.asarray(v) for v in harness.symmetries(image)]
    assert len(views) == 8 and np.array_equal(views[0], np.asarray(image))
    assert len({v.tobytes() for v in views}) == 8                       # the random picture has no symmetry
    a = np.asarray(image)
    wanted = {np.rot90(m, k).tobytes() for m in (a, a[:, ::-1]) for k in range(4)}
    assert {v.tobytes() for v in views} == wanted                       # 4 quarter-turns, with and without a mirror


def test_the_average_is_over_all_eight_and_keeps_the_shape():
    images = [picture(), picture(8)]
    corner = lambda batch: np.array([[float(np.asarray(im)[0, 0, 0])] * 30 for im in batch])   # reads one corner
    out = harness.over_symmetries(corner)(images)
    assert out.shape == (2, 30)
    for row, im in zip(out, images):
        a = np.asarray(im)[:, :, 0].astype(float)
        assert np.allclose(row, (a[0, 0] + a[0, -1] + a[-1, 0] + a[-1, -1]) / 4)   # each corner lands there twice


def test_a_predict_that_ignores_orientation_is_unchanged():
    images = [picture(), picture()]
    mean = lambda batch: np.array([[float(np.asarray(im).mean())] * 30 for im in batch])
    assert np.allclose(harness.over_symmetries(mean)(images), mean(images))
