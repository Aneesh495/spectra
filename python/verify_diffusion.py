"""Audit native sparse sheaf diffusion against an independent graph-edge oracle.

The bounded fixture uses integer graph weights, integer state samples, and a
dyadic time step, so the exact dense oracle requires no floating tolerance.
Both supported CSC index conventions are tested with padded native buffers.
"""
import argparse
import ctypes
import json
import random
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / "build" / ("libspectra_kernel.dylib" if sys.platform == "darwin"
                            else "libspectra_kernel.so")
DOUBLE = ctypes.c_double
INTEGER = ctypes.c_int64
GUARD = 123456789.0
SIZES = (1, 2, 3, 7, 16, 63, 64, 65)


def load_kernel(path=LIBRARY):
    lib = ctypes.CDLL(str(path))
    function = lib.spectra_sheaf_diffuse
    function.argtypes = [INTEGER, DOUBLE, ctypes.POINTER(INTEGER), ctypes.POINTER(INTEGER),
                         ctypes.POINTER(DOUBLE), ctypes.POINTER(DOUBLE), ctypes.POINTER(DOUBLE)]
    function.restype = None
    return function


def graph_case(seed, n):
    """Undirected weighted graphs; some include isolated vertices/empty columns."""
    rng = random.Random(seed)
    edges = []
    limit = n - 1 if seed % 3 == 0 and n > 1 else n
    for u in range(limit):
        for v in range(u + 1, limit):
            if rng.randrange(8) == 0:
                edges.append((u, v, rng.randrange(1, 5)))
    # Some small cases must have at least one edge; others intentionally empty.
    if limit > 1 and seed % 4 == 1 and not edges:
        edges.append((0, 1, 2))
    return edges, [rng.randrange(-16, 17) for _ in range(n)]


def laplacian_csc(n, edges, base):
    columns = [dict() for _ in range(n)]
    for u, v, weight in edges:
        columns[u][u] = columns[u].get(u, 0) + weight
        columns[v][v] = columns[v].get(v, 0) + weight
        columns[u][v] = columns[u].get(v, 0) - weight
        columns[v][u] = columns[v].get(u, 0) - weight
    colptr, rowval, nzval = [base], [], []
    for col in columns:
        for row, value in sorted(col.items()):
            rowval.append(row + base)
            nzval.append(value)
        colptr.append(base + len(rowval))
    return colptr, rowval, nzval


def edge_oracle(values, edges, tau):
    """Compute flux from unordered edges, with no reliance on CSC encoding."""
    answer = [float(value) for value in values]
    for u, v, weight in edges:
        flux = tau * weight * (values[u] - values[v])
        answer[u] -= flux
        answer[v] += flux
    return answer


def native_step(kernel, values, edges, tau, base):
    n = len(values)
    colptr, rowval, nzval = laplacian_csc(n, edges, base)
    pointers = (INTEGER * len(colptr))(*colptr)
    # The leading sentinel supplies a harmless entry if an old implementation
    # subtracts one unconditionally. The output guard captures any such write
    # without addressing memory outside the allocated ctypes buffer.
    rows = (INTEGER * (len(rowval) + 1))(1, *rowval)
    weights = (DOUBLE * (len(nzval) + 1))(0, *nzval)
    source = (DOUBLE * n)(*values)
    output = (DOUBLE * (n + 2))(GUARD, *([0.0] * n), GUARD)
    row_pointer = ctypes.cast(ctypes.byref(rows, ctypes.sizeof(INTEGER)), ctypes.POINTER(INTEGER))
    weight_pointer = ctypes.cast(ctypes.byref(weights, ctypes.sizeof(DOUBLE)), ctypes.POINTER(DOUBLE))
    out_pointer = ctypes.cast(ctypes.byref(output, ctypes.sizeof(DOUBLE)), ctypes.POINTER(DOUBLE))
    kernel(n, tau, pointers, row_pointer, weight_pointer, source, out_pointer)
    return list(output)[1:-1], output[0] == GUARD and output[-1] == GUARD, list(source) == values


def audit(kernel, seed=20261224, repetitions=12):
    counts = {str(base): {"graphs": 0, "nonempty": 0, "oracleMismatches": 0,
                          "massFailures": 0, "constantFailures": 0, "guardFailures": 0,
                          "sourceMutationFailures": 0} for base in (0, 1)}
    for n in SIZES:
        for i in range(repetitions):
            edges, values = graph_case(seed + i, n)
            tau = 0.125
            expected = edge_oracle(values, edges, tau)
            constant = [3.0] * n
            for base in (0, 1):
                row = counts[str(base)]
                actual, guard, unchanged = native_step(kernel, values, edges, tau, base)
                fixed, constant_guard, constant_unchanged = native_step(kernel, constant, edges, tau, base)
                row["graphs"] += 1
                row["nonempty"] += bool(edges)
                row["oracleMismatches"] += actual != expected
                row["massFailures"] += sum(actual) != sum(values)
                row["constantFailures"] += fixed != constant
                row["guardFailures"] += not (guard and constant_guard)
                row["sourceMutationFailures"] += not (unchanged and constant_unchanged)
    return {"seed": seed, "sizes": list(SIZES), "repetitions": repetitions,
            "tau": 0.125, "indexBases": counts}


def passed(report):
    return all(row[key] == 0 for row in report["indexBases"].values()
               for key in ("oracleMismatches", "massFailures", "constantFailures",
                           "guardFailures", "sourceMutationFailures"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261224)
    parser.add_argument("--repetitions", type=int, default=12, choices=range(1, 101))
    args = parser.parse_args()
    report = audit(load_kernel(), args.seed, args.repetitions)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if passed(report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
