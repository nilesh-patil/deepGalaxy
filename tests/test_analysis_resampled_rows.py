"""A row's resampled RMSEs must not depend on which rows are stacked with it (search/analysis.py)."""

import numpy as np

from search import analysis


def test_a_rows_resamples_are_bit_identical_alone_and_inside_a_stack():
    rng = np.random.default_rng(3)
    for n_galaxies in (300, 2000):
        cells = rng.integers(1, 30, n_galaxies).astype(np.float64)
        # sums over several orders of magnitude, where the rounding of one matrix product over all rows would depend on
        # the number of rows
        sq = rng.random((9, n_galaxies)) * cells * rng.choice([1e-3, 1.0, 1e3], n_galaxies)
        stacked = analysis.resampled_rmse(sq, cells, n=300, seed=0)
        for row in range(len(sq)):
            alone = analysis.resampled_rmse(sq[row], cells, n=300, seed=0)
            assert np.array_equal(alone[0], stacked[row])
        pair = analysis.resampled_rmse(sq[7:9], cells, n=300, seed=0)
        assert np.array_equal(pair, stacked[7:9])
        assert np.array_equal(analysis.resampled_rmse(sq[::-1], cells, n=300, seed=0)[::-1], stacked)
