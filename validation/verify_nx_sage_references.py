"""Reproduce the published Sage reference values using only Python and local modules."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from niederreiter_xing.field_net_extension import FiniteField, _power
from niederreiter_xing import hermitian_net
from niederreiter_xing.nx_hermitian import hermitian_orders, hermitian_places
from niederreiter_xing.nx_plane_ring import PlaneRing, series_quotient


ROOT = Path(__file__).resolve().parents[1]


def pivots(rows, field):
    """Column positions of the pivots of a matrix over the given field."""
    basis = {}
    for source in rows:
        row = list(source)
        for i, entry in enumerate(row):
            if not entry:
                continue
            if i not in basis:
                inverse = field.inv(entry)
                basis[i] = [field.mul(inverse, x) for x in row]
                break
            row = [field.sub(x, field.mul(entry, b)) for x, b in zip(row, basis[i])]
    return sorted(basis)


def monomial_exponents(r, weight):
    return [(i, j) for j in range(r) for i in range(weight // r + 1)
            if r * i + (r + 1) * j <= weight]


def code_parameters(field, r, points, weight, vanish_at_origin):
    # The affine functions regular outside infinity have the one-point
    # monomial basis. All basis elements except 1 vanish at the origin.
    exponents = monomial_exponents(r, weight)
    if vanish_at_origin:
        exponents.remove((0, 0))
    rows = [[field.mul(_power(x, i, field.mul), _power(y, j, field.mul))
             for x, y in points] for i, j in exponents]
    return {"length": len(points), "dimension": len(pivots(rows, field))}


def store(group, name, actual, expected, sources):
    group[name] = {"passed": actual == expected, "source_ids": sources, "observed": actual}
    if actual != expected:
        group[name]["expected"] = expected


def curve_checks(reference, r, published, derived):
    key = f"gf{r*r}"
    case = reference[key]
    net = hermitian_net(r, s=1, m=1, digit_order="givaro")
    field = net.field
    digit_sources = [case["digit_source"]]
    modulus_sources = [case["modulus_source"]]
    store(published, f"{key}_modulus", list(field.modulus), case["modulus"], modulus_sources)
    forward = [digits[0] for digits in net._index_digits(0, field.q)]
    reverse = net._reverse
    store(published, f"{key}_digit_map", forward, case["digit_to_element"], digit_sources)
    store(derived, f"{key}_inverse_digit_map",
          [reverse[x] for x in case["digit_to_element"]], list(range(field.q)), digit_sources)

    all_places = list(hermitian_places(field, r))
    finite = [point for point in all_places if point is not None]
    if r == 2:
        rec = case["sage_evaluation_code_3Q"]
        source = [rec["source"]]
        ordered = [tuple(p) for p in rec["derived_affine_places_in_column_order"]]
        store(derived, "gf4_affine_places", sorted(map(list, finite)), sorted(map(list, ordered)), source)
        a = field.p
        columns = [(field.add(1, field.add(y, field.mul(a, x))), field.add(y, x),
                    field.mul(field.add(a, 1), x)) for x, y in ordered]
        matrix = list(map(list, zip(*columns)))
        store(published, "gf4_3Q_evaluation_matrix", matrix, rec["matrix_in_polynomial_encoding"], source)
        rec = case["sage_evaluation_code_5Q"]
        params = code_parameters(field, r, finite, 5, False)
    else:
        rec = case["sage_evaluation_code_18Q_minus_O"]
        store(derived, "gf9_total_places", len(all_places),
              rec["derived_total_rational_places"], [rec["source"]])
        evaluation_points = [p for p in finite if list(p) != case["O"]]
        params = code_parameters(field, r, evaluation_points, 18, True)
    store(published, f"{key}_evaluation_code", params,
          {k: rec[k] for k in ("length", "dimension")}, [rec["source"]])

    local = reference["derived_local_checks"][key]
    precision = local["precision_exclusive"]
    origin = (0, 0, 1)
    # On this chart the free coordinate is x and the local parameter is z=x.
    ring = PlaneRing(field, {(0, r, 1): 1, (0, 1, r): 1, (r + 1, 0, 0): field.neg(1)})
    jets = dict(zip(ring.monomials(1), ring.jets(1, origin, precision)))
    sparse_y = [[i, c] for i, c in enumerate(jets[(0, 1, 0)]) if c]
    source = ["hermitian_rr"]
    store(derived, f"{key}_origin_y", sparse_y, local["y_nonzero"], source)
    # On the affine chart which sets Z=1, homogenizing each monomial
    # to the same degree leaves its local coefficients unchanged.
    exponents = monomial_exponents(r, r * (r - 1))
    degree = max(i + j for i, j in exponents)
    jets = dict(zip(ring.monomials(degree), ring.jets(degree, origin, precision)))
    rows = [jets[i, j, degree-i-j] for i, j in exponents]
    store(derived, f"{key}_LD_pivots", pivots(rows, field), local["pivots_LD"], source)
    if "first_nine_nonpivots" in local:
        store(derived, "gf9_retained_orders", hermitian_orders(r, 9),
              local["first_nine_nonpivots"], ["hermitian_rr", "nx"])


def sage_completion_checks(reference, published):
    # In the published model y²+y+x+1/x=0 the uniformizer is u=xy.
    # In the smooth plane chart v=x one has v³+v+uv+u²=0 and y=u/v.
    ref = reference["sage_local_gf2"]
    field = FiniteField(2)
    ring = PlaneRing(field, {(0, 3, 0): 1, (0, 1, 2): 1, (1, 1, 1): 1, (2, 0, 1): 1})
    px, py = (ref[f"expected_{coord}"]["precision_exclusive"] for coord in ("x", "y"))
    # v has valuation 2; u/v has valuation -1. To recover the latter
    # through degree py-1 we need v/u² through degree py.
    coordinate = ring.monomials(1).index((0, 1, 0))
    v = ring.jets(1, (0, 0, 1), max(px, py + 3))[coordinate]
    x_support = [i for i, c in enumerate(v[:px]) if c]
    y = series_quotient([1] + [0] * py, v[2:], py + 1, field)
    y_support = [i-1 for i, c in enumerate(y) if c]
    for coord, result in (("x", x_support), ("y", y_support)):
        store(published, f"gf2_completion_{coord}", result,
              ref[f"expected_{coord}"]["nonzero_exponents"], [ref["source"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=ROOT / "nx_sage_reference.json")
    parser.add_argument("--output", type=Path, default=ROOT / "comparison_results" / "nx_sage_checks.json")
    args = parser.parse_args()
    data = args.reference.read_bytes()
    reference = json.loads(data)
    if reference["schema_version"] != 1:
        parser.error("unsupported reference schema")
    published, derived = {}, {}
    for r in (2, 3):
        curve_checks(reference, r, published, derived)
    sage_completion_checks(reference, published)
    checks = list(published.values()) + list(derived.values())
    report = {
        "status": "passed" if all(c["passed"] for c in checks) else "failed",
        "execution": "Offline pure Python. Expected values are from static references.",
        "reference_file": args.reference.name,
        "reference_sha256": sha256(data).hexdigest(),
        "sources": reference["sources"],
        "published_outputs": published,
        "derived_checks": derived,
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{report['status']}: {sum(c['passed'] for c in checks)}/{len(checks)} checks; {args.output}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    raise SystemExit(main())
