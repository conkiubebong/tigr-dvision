# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare the native float64 matrix kernels to NumPy."""

import argparse
from pathlib import Path
from subprocess import check_output

import numpy as np


def sequence(rows, cols, marker):
    return (((np.arange(rows * cols, dtype=np.int64) * 71 + marker) % 101 - 50) / 128.0).reshape(rows, cols)


def verify(driver):
    check_output([driver, "check"], timeout=10)
    for m, k, n in ((1, 1, 1), (3, 2, 4), (3, 129, 35), (2, 11, 2), (35, 44, 70),
                    (257, 33, 19), (3, 0, 4), (0, 4, 10), (3, 2, 0)):
        result = check_output([driver, str(m), str(k), str(n), "1", "full"], timeout=20).split()
        matrix = np.array(result, dtype=np.int64).reshape(m, n) / 16384.0
        expected = sequence(m, k, 19) @ sequence(k, n, 31)
        np.testing.assert_array_equal(matrix, expected, err_msg=f"{m}x{k} by {k}x{n}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("driver", type=Path)
    args = parser.parse_args()
    verify(args.driver.resolve())
    print("PASS float64 products, zero dimensions, transpose, dot and exact NumPy comparison")
