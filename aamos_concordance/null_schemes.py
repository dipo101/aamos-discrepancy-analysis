"""How the permutation null rearranges the self-reports: plain shuffle or time-ordered blocks.

A plain shuffle assumes that a patient's answers are exchangeable, i.e. that
one day says nothing about the next. In AAMOS-00 they are not: the lag-1
autocorrelation of both signals is clearly positive for most patients. When
two *independent* signals each drift slowly they line up by chance more often
than shuffled ones do, so the shuffle null is too narrow and the test is
anti-conservative. In simulation (independent zero-heavy counts, n = 60 and
160) its false-positive rate at a nominal 5 % is 10-11 % at a lag-1
autocorrelation of 0.5 and 20-24 % at 0.7.

The block schemes keep the short-range order. The answers are put in time
order, the sequence is rotated by a random offset, cut into blocks of ``L``
consecutive answers, and the blocks are permuted. In the same simulation
blocks of 7 give 3-8 % throughout, including when there is no
autocorrelation.

* ``block`` (**primary**): blocks of 7 answers (about a week) for a record of
  56 or more, blocks of 4 for a shorter one. The rule depends on the record
  length only and was fixed on 2026-12-28, before any validation data arrived.
  56 is eight blocks of 7. Fewer blocks leave too few arrangements: with 29
  answers and 56 patients, blocks of 7 cannot pass Bonferroni whatever the
  agreement, while blocks of 4 can.
* ``shuffle`` (omitted from the world id, so ids from before the axis existed
  keep their meaning): v1's test, kept as a comparison.
* ``block7``, ``block4``, ``block14``: one fixed length for everyone, to show
  the result does not hinge on it.

Blocks are of consecutive *answers*, not calendar days, so a run of missed
questionnaires sits inside a block. Few blocks means few arrangements: a
patient with 9 or 10 answers has two blocks and cannot reach a small p-value.
That is a property of the data, not a failure of the test, and
:func:`attainable_p` reports it.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

BLOCK_LENGTHS: Dict[str, int] = {"block7": 7, "block4": 4, "block14": 14}
PRIMARY_NULL_SCHEME = "block"
NULL_SCHEMES = ("shuffle", PRIMARY_NULL_SCHEME, *BLOCK_LENGTHS)
DEFAULT_NULL_SCHEME = "shuffle"  # the one a world id leaves out, not the primary one
LONG_RECORD, LONG_BLOCK, SHORT_BLOCK = 56, 7, 4


def block_length_for(null_scheme: str, n_answers: int) -> Optional[int]:
    """Block length a scheme uses for a record of ``n_answers``; ``None`` for the plain shuffle."""
    if null_scheme == "shuffle":
        return None
    if null_scheme == PRIMARY_NULL_SCHEME:
        return LONG_BLOCK if n_answers >= LONG_RECORD else SHORT_BLOCK
    return BLOCK_LENGTHS[null_scheme]


def block_permutations(time_order: Sequence[int], block_length: int, random_seed: int, perm_indices: Sequence[int]) -> np.ndarray:
    """Index matrix ``(len(perm_indices), n)`` of block permutations, for ``engine.run_patient``.

    ``time_order`` lists the row positions in chronological order. Entry
    ``[k, i]`` is the row whose self-report row ``i`` receives. Each index has
    its own seed, so the result does not depend on how indices are chunked.
    """
    order = np.asarray(time_order, dtype=np.intp)
    n = len(order)
    if block_length < 1:
        raise ValueError(f"block_length must be at least 1, got {block_length}")
    if not np.array_equal(np.sort(order), np.arange(n)):
        raise ValueError("time_order must be a permutation of the row positions")
    starts = np.arange(0, n, block_length)
    out = np.empty((len(perm_indices), n), dtype=np.intp)
    for row, k in enumerate(perm_indices):
        rng = np.random.default_rng([int(random_seed), int(k)])
        rotated = np.roll(order, -int(rng.integers(n))) if n else order
        moved = np.concatenate([rotated[s:s + block_length] for s in starts[rng.permutation(len(starts))]]) if n else order
        out[row, order] = moved
    return out


def attainable_p(values: Sequence[float], P: np.ndarray) -> float:
    """Smallest p-value these draws could give: the share that reproduce the observed self-report sequence."""
    v = np.asarray(values, dtype=float)
    same = (v[P] == v[None, :]) | (np.isnan(v[P]) & np.isnan(v)[None, :])
    return float((same.all(axis=1).sum() + 1) / (P.shape[0] + 1))
