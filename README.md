# Niederreiter–Xing digital nets

Exact, finite digital nets over finite fields, extracted from a research implementation. The core uses only the Python standard library. Optional PyTorch and JAX backends generate batches of points with integer finite-field arithmetic.

## Install and use

Requires Python 3.10 or later. From this checkout:

```sh
python -m pip install .
```

```python
from niederreiter_xing import hermitian_net

net = hermitian_net(r=2, s=4, m=5)
print(net.generate_point(1))
points = net.points(start=0, count=1024)
numerators = net.numerators(count=8)  # exact, common denominator net.q**net.m
for batch in net.iter_points(batch_size=256):
    pass
```

Install `'.[torch]'` or `'.[jax]'` to use `backend="torch"` or `backend="jax"`. Devices default to CPU. GPU execution depends on the selected framework and has not been validated by the core tests. JAX enables 64-bit arithmetic. Tensor backends restrict field labels to signed 64-bit representable values; use `digits()` when coordinate numerators exceed that range.

## Scope and conventions

The built-in Hermitian construction uses `y**r + y = x**(r+1)` over GF(r²), with prime-power r and at most r³−1 coordinate places. The public API also includes `FiniteField`, `RationalFunctionField`, `PlaneCurve`, `RiemannRochField` and `NiederreiterXingNet`. The rational model supports arbitrary supported finite fields. The plane model builds local expansions and divisor spaces for smooth projective plane curves. Other function fields require a user-supplied exact Riemann–Roch basis-jet provider; this is not an automatic implementation for every algebraic function field.

Each object represents a **finite indexed net with q^m indices and m output digits**, not an unbounded sequence API. `size` counts indices; it does not guarantee distinct points. For example, `hermitian_net(2, 1, 2)` has 16 indices but only 4 distinct exact coordinates. A full column rank of the stacked generating matrices is needed for injectivity; the two archived examples satisfy this condition. The theoretical rational-place bound is t ≤ g when m ≥ g, subject to valid geometric inputs and basis jets. Field labels are polynomial-basis integer codes, input index digits run from least to most significant, and output digits run from most to least significant. `digit_order="givaro"` supports the two documented archive fields; an explicit permutation can specify another alphabet. Floating point coordinates are rounded and clipped below 1; compare `digits()` or `numerators()` for exact equality.

See [construction details and references](docs/NIEDERREITER_XING.md). The Russian research document is retained with its original command names; use the commands below for the packaged layout.

## Validation

```sh
python -m unittest discover -s tests -v
python validation/verify_nx_rr.py --backends python
python validation/verify_nx_plane.py
python validation/verify_nx_api.py --backends python
python validation/verify_nx_sage_references.py --output audit_results/sage_checks.json
```

Core tests exhaustively count elementary intervals for the GF(4), s=4, m=5 example and confirm exact t=1, and verify t=0 rational nets. Larger and backend checks require optional dependencies:

```sh
python -m pip install '.[validation]'
python validation/verify_nx_linear.py
python validation/verify_nx_rr.py
python validation/verify_nx_api.py
python validation/verify_niederreiter_xing.py --output audit_results/full.json
python -m niederreiter_xing.nx_reference_compare --schema
python -m niederreiter_xing.compare_nx_sobol --full --output-dir audit_results/sobol
```

`comparison_results/` contains historical outputs copied from the supplied archive, not evidence that all those experiments were rerun on your machine. The original pinned macOS/Python 3.9 reproduction environment is preserved as `requirements-archive.txt`; use package extras for supported newer environments. Saved Sage references cover selected published quantities and local expansions, not an independent full reference dump of the NX matrices. The Sobol comparisons are workload-specific and do not establish universal superiority.

See the [2026-12-02 audit](docs/AUDIT.md) for checks reproduced from the archive and their limits.

Licensed under the [MIT License](LICENSE).
