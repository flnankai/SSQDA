"""Paired-speaker test of ordinary recording-level covariance in UCI ISOLET M/N."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from threadpoolctl import threadpool_limits

from isolet_data import SOURCES, _read


PAIR_SEED = 20261124
BOOT_SEED = 20261125
DRAWS = 99_999
WORKERS = 25


def verified_training_speakers():
    """Return (speaker, letter, take, feature) for the two double-letter cohorts."""
    x, y, indices, labels = _read(*SOURCES[0])
    expected = np.repeat(np.arange(1, 27), 2)
    if not np.array_equal(labels[:3120], np.tile(expected, 60)):
        raise ValueError("Expected 60 complete A,A,...,Z,Z speaker blocks")
    chosen = indices < 3120
    if not np.array_equal(y[chosen], np.tile([0, 0, 1, 1], 60)):
        raise ValueError("Unexpected M/N recording order")
    speakers = x[chosen].reshape(60, 2, 2, 617)
    if not np.isfinite(speakers).all() or np.abs(speakers).max() > 1:
        raise ValueError("Unexpected feature range")
    return speakers


def contrast_gram(speakers, pairs):
    """Compute <Z_g,Z_h> using dot products of the constituent rank-one matrices."""
    left, right = speakers[pairs[:, 0]], speakers[pairs[:, 1]]
    # For each letter take all four cross-speaker differences, each with weight 1/8.
    differences = (left[:, :, :, None, :] - right[:, :, None, :, :]).reshape(
        len(pairs), 8, speakers.shape[-1])
    signs = np.repeat([1.0, -1.0], 4)
    products = np.einsum("gip,hjp->ghij", differences, differences, optimize=True)
    gram = np.einsum("ghij,i,j->gh", products**2, signs, signs, optimize=True) / 64
    # Independently verify the first cross-block product by forming both covariance contrasts.
    trial = [v.T @ (signs[:, None] * v) / 8 for v in differences[:2]]
    np.testing.assert_allclose(gram[0, 1], np.vdot(*trial), rtol=1e-11, atol=1e-9)
    np.testing.assert_allclose(gram, gram.T, rtol=1e-11, atol=1e-9)
    np.fill_diagonal(gram, 0)
    return gram


def multiplier_test(gram, draws=DRAWS, workers=WORKERS, seed=BOOT_SEED):
    n = len(gram)
    observed = gram.sum()
    # The batch seeds also make the answer independent of the number of workers.
    sizes = [min(1000, draws-i) for i in range(0, draws, 1000)]
    seeds = np.random.SeedSequence(seed).spawn(len(sizes))

    def count_exceedances(task):
        size, child = task
        rng = np.random.default_rng(child)
        w = (2*rng.integers(0, 2, size=(size, n), dtype=np.int8)-1).astype(float)
        quadratic = np.einsum("bi,bi->b", w @ gram, w)
        return int(np.count_nonzero(quadratic >= observed - 1e-12*max(1,abs(observed))))

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=workers) as pool:
        hits = sum(pool.map(count_exceedances, zip(sizes, seeds)))
    return dict(speakers=2*n, blocks=n, draws=draws, exceedances=hits,
                statistic=observed/(n*(n-1)), p_value=(hits+1)/(draws+1))


def analyze(speakers):
    pairs = np.random.default_rng(PAIR_SEED).permutation(len(speakers)).reshape(-1, 2)
    with threadpool_limits(limits=1):
        gram = contrast_gram(speakers, pairs)
    return multiplier_test(gram)


if __name__ == "__main__":
    from isolet_cov_pairing import load_training_speakers

    primary = verified_training_speakers()
    full, audit = load_training_speakers()
    np.testing.assert_array_equal(primary, full[:len(primary)])
    print(json.dumps({"primary": analyze(primary), "all_training": analyze(full),
                      "recording_matches": audit["matching_checks"]["later60_all_other"]},
                     indent=2))
