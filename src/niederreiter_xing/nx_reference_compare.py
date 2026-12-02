"""Compare an offline Hermitian NX reference dump against the public generator.

Run `python3 nx_reference_compare.py --schema` for the JSON contract.
Matrix entries use polynomial-basis field-element codes. Point coordinates
are integer numerators, with denominator (r**2)**m. All indices are zero-based.
The reference JSON is read into memory. New points are generated in batches.
An exact match says the supplied arrays agree. The producer of a dump is
external to this comparison.

Hand-computed synthetic example. In GF(4) with alpha^2=alpha+1, the
coordinate place is (1,alpha). With z=x, y=z^3+O(z^6), the retained
orders are 2 and 3. Expanding (1+z)^2/T and (1+z)/T for
T=alpha+1+z+y gives the two displayed matrix rows.

>>> sample = {"r": 2, "s": 1, "m": 2, "base_place": None, "expansion_place": [0,0],
...           "places": [[1,2]], "modulus": [1,1,1], "digit_order": [0,2,3,1],
...           "convention": CONVENTION, "matrices": [[[3,2],[2,0]]],
...           "numerators": [[v] for v in [0,14,7,9,8,6,15,1,12,2,11,5,4,10,3,13]]}
>>> result = compare(sample, chunk=3)
>>> result["status"], result["matrix_entries_matched"], result["points_matched"]
('match', 4, 16)
>>> compare(dict(sample, digit_order=[0,3,2,1]))["difference"]
{'array': 'numerators', 'index': [1, 0], 'reference': 14, 'computed': 11}
"""

import argparse
import json
import sys
from pathlib import Path


CONVENTION = {
    "functions": "tangent-quotient",
    "local_parameter": "x-in-normalized-chart",
    "basis": "projected-L(2gO)-monomials",
}

SCHEMA = {
    "r": "prime power >= 2; curve y^r+y=x^(r+1) over GF(q), q=r^2",
    "s": "positive number of coordinate places",
    "m": "positive number of digits in each coordinate",
    "modulus": "monic irreducible of GF(q), prime-field coefficients in ascending order",
    "base_place": "null for O, otherwise [x,y] in polynomial-basis element codes",
    "expansion_place": "same encoding as base_place",
    "places": "ordered array of s coordinate places, all places distinct",
    "digit_order": "permutation fixing zero: digit -> polynomial-basis element code",
    "convention": CONVENTION,
    "matrices": "optional [s][m][m] field codes; coordinate, digit row, index column",
    "numerators": "optional [q^m][s] integers in [0,q^m), in original point order",
    "requirements": [
        "Supply matrices, numerators, or both. A numeral array must contain every point.",
        "Input index digits are least significant first; output matrix rows are most significant first.",
        "Element code sum_i c_i*p^i represents sum_i c_i*alpha^i modulo modulus, 0 <= c_i < p.",
        "Move the base to O by the Hermitian translation then projective Y/Z swap if needed; "
        "translate the expansion place to (0,0) in that chart.",
        "At normalized P=(a,b), row j>=1 uses (x-a)^h / (y-b-a^r*(x-a))^k, "
        "k=ceil(j/(r+1)), h=k*(r+1)-j. Use z=x at the normalized origin.",
        "Project the Taylor jet along the basis x^i*y^l of L(2gO), r*i+(r+1)*l<=2g, "
        "0<=l<r, before retaining the first m nonpivot orders.",
    ],
}


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be a JSON integer >= {minimum}")
    return value


def _array(value, name, size=None):
    if not isinstance(value, list):
        raise ValueError(f"{name} must be an array")
    if size is not None and len(value) != size:
        raise ValueError(f"{name} must have {size} entries, found {len(value)}")
    return value


def _place(value, name, q):
    if value is None:
        return None
    pair = _array(value, name, 2)
    if any(type(c) is not int or not 0 <= c < q for c in pair):
        raise ValueError(f"{name} coordinates must be field codes in [0, {q})")
    return tuple(pair)


def _difference(reference_row, actual_row, limit, label, prefix):
    if len(actual_row) != len(reference_row):
        raise ArithmeticError(f"computed {label}{prefix} has {len(actual_row)} entries, expected {len(reference_row)}")
    for column, (reference, actual) in enumerate(zip(reference_row, actual_row)):
        if type(reference) is not int or not 0 <= reference < limit:
            raise ValueError(f"{label}{prefix + [column]} must be a JSON integer in [0, {limit})")
        if reference != actual:
            return {"array": label, "index": prefix + [column], "reference": reference, "computed": int(actual)}
    return None


def compare(reference, chunk=4096, backend="python"):
    from niederreiter_xing import hermitian_net

    _integer(chunk, "chunk", 1)
    required = {"r", "s", "m", "modulus", "places", "base_place", "expansion_place", "digit_order", "convention"}
    if not isinstance(reference, dict):
        raise ValueError("the reference must be a JSON object")
    missing = required - reference.keys()
    if missing:
        raise ValueError("missing reference fields: " + ", ".join(sorted(missing)))
    if "matrices" not in reference and "numerators" not in reference:
        raise ValueError("supply matrices, numerators, or both")
    if reference["convention"] != CONVENTION:
        raise ValueError(f"unsupported or incomplete convention; expected {json.dumps(CONVENTION)}")
    r = _integer(reference["r"], "r", 2)
    s = _integer(reference["s"], "s", 1)
    m = _integer(reference["m"], "m", 1)
    q, total = r*r, r**(2*m)
    for key, expected in (("q", q), ("denominator", total)):
        if key in reference and _integer(reference[key], key) != expected:
            raise ValueError(f"{key} must equal {expected}")
    modulus = _array(reference["modulus"], "modulus")
    for i, c in enumerate(modulus):
        _integer(c, f"modulus[{i}]")
    digit_order = _array(reference["digit_order"], "digit_order", q)
    if any(type(c) is not int for c in digit_order):
        raise ValueError("digit_order entries must be JSON integers")
    places = [_place(p, f"places[{i}]", q) for i, p in enumerate(_array(reference["places"], "places", s))]
    if "matrices" in reference:
        _array(reference["matrices"], "matrices", s)
    if "numerators" in reference:
        _array(reference["numerators"], "numerators", total)
    net = hermitian_net(r, s, m, backend=backend, modulus=modulus, places=places, digit_order=digit_order,
                        base_place=_place(reference["base_place"], "base_place", q),
                        expansion_place=_place(reference["expansion_place"], "expansion_place", q))
    result = {"r": r, "q": q, "s": s, "m": m, "denominator": total, "backend": backend,
              "matrix_entries_matched": 0, "points_matched": 0,
              "full_matrices_match": None, "full_point_set_match": None}
    if "matrices" in reference:
        if len(net.matrices) != s:
            raise ArithmeticError(f"generator returned {len(net.matrices)} matrices, expected {s}")
        for axis, ref_matrix in enumerate(reference["matrices"]):
            _array(ref_matrix, f"matrices[{axis}]", m)
            if len(net.matrices[axis]) != m:
                raise ArithmeticError(f"computed matrices[{axis}] has {len(net.matrices[axis])} rows, expected {m}")
            for row, ref_row in enumerate(ref_matrix):
                _array(ref_row, f"matrices[{axis}][{row}]", m)
                diff = _difference(ref_row, net.matrices[axis][row], q, "matrices", [axis, row])
                if diff:
                    result["matrix_entries_matched"] += diff["index"][-1]
                    return dict(result, status="mismatch", full_matrices_match=False, difference=diff)
                result["matrix_entries_matched"] += m
        result["full_matrices_match"] = True
    if "numerators" in reference:
        for start in range(0, total, chunk):
            count = min(chunk, total - start)
            actual = net.numerators(start, count)
            if not isinstance(actual, list):
                actual = actual.tolist()
            if len(actual) != count:
                raise ArithmeticError(f"batch starting at point {start} returned {len(actual)} points, expected {count}")
            for offset, computed in enumerate(actual):
                i = start + offset
                ref_row = _array(reference["numerators"][i], f"numerators[{i}]", s)
                diff = _difference(ref_row, computed, total, "numerators", [i])
                if diff:
                    return dict(result, status="mismatch", full_point_set_match=False, difference=diff)
                result["points_matched"] += 1
        result["full_point_set_match"] = True
    return dict(result, status="match")


def _unique_keys(items):
    mapping = {}
    for key, value in items:
        if key in mapping:
            raise ValueError(f"duplicate JSON key {key!r}")
        mapping[key] = value
    return mapping


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path, nargs="?")
    parser.add_argument("--schema", action="store_true", help="print the expected JSON format")
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--backend", choices=("python", "torch", "jax"), default="python")
    args = parser.parse_args(argv)
    if args.schema:
        print(json.dumps(SCHEMA, indent=2))
        return 0
    if args.reference is None:
        parser.error("supply a reference JSON file or --schema")
    try:
        with args.reference.open(encoding="utf-8") as stream:
            reference = json.load(stream, object_pairs_hook=_unique_keys)
        report = compare(reference, args.chunk, args.backend)
    except (ValueError, TypeError, OSError, ArithmeticError, ImportError, RuntimeError) as error:
        print(json.dumps({"status": "error", "error": str(error)}, ensure_ascii=False))
        return 2
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["status"] == "match" else 1


if __name__ == "__main__":
    sys.exit(main())
