"""Reconstruct anonymous ISOLET training speakers and audit the repeat pairing."""
from io import BytesIO

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from isolet_data import SOURCES, _raw


def _training_rows():
    raw = _raw(*SOURCES[0])
    records = np.loadtxt(BytesIO(raw), delimiter=",")
    if records.shape != (6238, 618) or not np.isfinite(records).all():
        raise ValueError("Unexpected training-file dimensions or values")
    return records


def _match(first, second, letters):
    """Compare two passes with distances averaged across mutually observed letters."""
    total = np.zeros((len(first), len(second)))
    observed = np.zeros_like(total)
    for letter in letters:
        u, v = first[:, letter-1], second[:, letter-1]
        a = np.flatnonzero(np.isfinite(u[:, 0]))
        b = np.flatnonzero(np.isfinite(v[:, 0]))
        available = np.ix_(a, b)
        total[available] += cdist(u[a], v[b], metric="sqeuclidean")
        observed[available] += 1
    distances = total / observed
    identity = np.arange(len(first))
    rows, cols = linear_sum_assignment(distances)
    return {
        "letters": list(letters),
        "min_letters_compared": int(observed.min()),
        "first_to_second_nearest": int(np.sum(distances.argmin(axis=1) == identity)),
        "second_to_first_nearest": int(np.sum(distances.argmin(axis=0) == identity)),
        "one_to_one_matches": int(np.sum(rows == cols)),
    }


def load_training_speakers():
    """Return X[speaker, M/N, repeat, feature] and checks; the test file is never read.

    The first 60 speaker blocks contain both utterances of each letter together.
    For the remaining 60, the file contains pass 1 through all speakers, followed
    by pass 2 in the same speaker order. The donor does not supply speaker IDs
    with these feature rows. Check that order on letters outside the M/N analysis.
    """
    records = _training_rows()
    labels = records[:, -1].astype(int)
    cuts = np.flatnonzero(np.diff(labels) < 0) + 1
    blocks = np.split(np.arange(len(labels)), cuts)
    alphabet = np.arange(1, 27)
    if len(blocks) != 180:
        raise ValueError("Unexpected number of ordered alphabet blocks")
    for rows in blocks[:60]:
        if not np.array_equal(labels[rows], alphabet.repeat(2)):
            raise ValueError("Unexpected label order among the first 60 speakers")
    first_speakers = records[:3120, :-1].reshape(60, 26, 2, 617)
    first_speakers = first_speakers.transpose(0, 2, 1, 3)

    rounds = np.full((120, 26, 617), np.nan)
    missing_f = []
    for i, rows in enumerate(blocks[60:]):
        order = labels[rows]
        if np.array_equal(order, alphabet[alphabet != 6]):
            missing_f.append(i + 1)
        elif not np.array_equal(order, alphabet):
            raise ValueError("Unexpected label order in later alphabet passes")
        rounds[i, order-1] = records[rows, :-1]
    if missing_f != [85, 109]:
        raise ValueError("Unexpected missing alphabet entries")
    later_speakers = np.stack((rounds[:60], rounds[60:]), axis=1)

    all_other = [i for i in alphabet.tolist() if i not in (13, 14)]
    lower = [i for i in range(1, 13) if i != 6]
    upper = list(range(15, 27))
    checks = {
        "first60_all_other": _match(first_speakers[:, 0], first_speakers[:, 1], all_other),
        "later60_all_other": _match(rounds[:60], rounds[60:], all_other),
        "later60_A_to_L_excluding_F": _match(rounds[:60], rounds[60:], lower),
        "later60_O_to_Z": _match(rounds[:60], rounds[60:], upper),
    }
    if any(item["one_to_one_matches"] != 60 for item in checks.values()):
        raise ValueError("Non-M/N acoustic features do not corroborate repeat order")
    target = np.concatenate((first_speakers[:, :, 12:14], later_speakers[:, :, 12:14]))
    target = np.ascontiguousarray(target.transpose(0, 2, 1, 3))
    if target.shape != (120, 2, 2, 617) or len(np.unique(target.reshape(-1, 617), axis=0)) != 480:
        raise ValueError("Expected four distinct M/N recordings per speaker")
    return target, {
        "training_sha256": SOURCES[0][1],
        "first_paired_blocks": 60,
        "later_speaker_pairs": 60,
        "later_rounds_missing_F_one_based": missing_f,
        "distinct_target_recordings": 480,
        "matching_checks": checks,
    }
