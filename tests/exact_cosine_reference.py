"""The direct dense float64 computations the exact cosine searches are tested against.

Not a test module: the random rows, the population statistics and the dense cosines
the tests of :mod:`protea_method.fused_cosine` compare with.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
from scipy.sparse import csr_array

#: The offset PROTEA's word statistics add to every standard deviation.
STANDARD_DEVIATION_OFFSET = 1e-6


def frequency_rows(
    rng: np.random.Generator,
    shape: tuple[int, int],
    words: tuple[int, int] = (3, 30),
    empty: Collection[int] = (),
) -> csr_array:
    """Rows of frequencies (each row's weights over its total), canonical; ``empty`` rows hold none.

    The weights are continuous rather than small counts: two pairs whose cosines are
    equal in exact arithmetic but rounded differently would be ordered by rounding
    noise, in the search and in the dense computation alike.
    """
    n_rows, n_columns = shape
    rows: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for row in range(n_rows):
        if row in empty:
            continue
        held = rng.choice(n_columns, size=int(rng.integers(words[0], words[1] + 1)), replace=False)
        counts = rng.uniform(0.5, 4.0, size=held.size)
        rows += [row] * held.size
        columns += held.tolist()
        values += (counts / counts.sum()).tolist()
    return csr_array((values, (rows, columns)), shape=shape)


def population_statistics(population: csr_array) -> tuple[np.ndarray, np.ndarray]:
    """Each column's mean and standard deviation plus the offset, as PROTEA stores them."""
    dense = population.toarray()
    mean = dense.mean(axis=0)
    spread = np.sqrt(np.maximum((dense * dense).mean(axis=0) - mean * mean, 0.0))
    return mean, spread + STANDARD_DEVIATION_OFFSET


def unit_rows(matrix: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length; the ``zero`` rows, and rows of norm 0, are zero vectors."""
    norms = np.linalg.norm(matrix, axis=1)
    out = np.zeros_like(matrix, dtype=np.float64)
    scaled = ~zero & (norms > 0)
    out[scaled] = matrix[scaled] / norms[scaled, None]
    return out


def stored_nothing(rows: csr_array) -> np.ndarray:
    """The rows with no stored non-zero value."""
    return np.asarray(np.asarray(np.abs(rows).sum(axis=1)).ravel() == 0, dtype=bool)


def standardised_units(
    rows: csr_array, mean: np.ndarray, standard_deviation: np.ndarray
) -> np.ndarray:
    """``z = (f - mean) / sd`` over every column, unit length; a row storing nothing is zero."""
    return unit_rows((rows.toarray() - mean) / standard_deviation, stored_nothing(rows))


def plain_units(rows: csr_array) -> np.ndarray:
    return unit_rows(rows.toarray(), stored_nothing(rows))


def dense_units(matrix: np.ndarray) -> np.ndarray:
    return unit_rows(np.asarray(matrix, dtype=np.float64), np.zeros(matrix.shape[0], dtype=bool))


def nearest(
    distances: np.ndarray, accessions: list[str], k: int, threshold: float | None = None
) -> list[list[tuple[str, float]]]:
    """Each row's k smallest distances, by distance then position, the threshold applied after."""
    out = []
    for row in distances:
        order = np.lexsort((np.arange(row.size), row))[:k]
        out.append(
            [
                (accessions[i], float(row[i]))
                for i in order
                if threshold is None or row[i] <= threshold
            ]
        )
    return out


def assert_same_neighbours(
    got: list[list[tuple[str, float]]],
    expected: list[list[tuple[str, float]]],
    tolerance: float = 1e-12,
) -> None:
    """The same neighbours in the same order, every distance within ``tolerance``."""
    assert len(got) == len(expected)
    for query, (got_hits, expected_hits) in enumerate(zip(got, expected, strict=True)):
        assert [a for a, _ in got_hits] == [a for a, _ in expected_hits], f"query {query}"
        for (_, got_distance), (_, expected_distance) in zip(got_hits, expected_hits, strict=True):
            assert abs(got_distance - expected_distance) <= tolerance, f"query {query}"
