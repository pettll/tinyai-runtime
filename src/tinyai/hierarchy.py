"""Adaptive predictive resolution: a cheap byte predictor refined by a bit predictor.

The question this module supports is whether a predictor can run a cheap
byte-level model first and pay for a bit-level model only when the byte-level
uncertainty warrants it.

Chain rule, and why refinement is not circular
----------------------------------------------
A distribution ``P(byte | ctx)`` over 256 values already induces exact bit
conditionals by marginalisation: with bits written most significant first, the
bytes sharing a given prefix form a contiguous block, so

    P(bit_i = b | b_0 .. b_(i-1), ctx) = mass(prefix + b) / mass(prefix)

and multiplying the eight conditionals back together returns exactly
``P(byte | ctx)``. Re-expressing a byte model at bit resolution therefore adds
nothing. Refinement can only help if the bit-level model conditions on
something the byte model does not see. The models used here are the two Step 1
baselines: a byte order-4 count model, and a bit count model with an order-16
bit context plus the position of the bit within its byte.

The refined distribution
------------------------
Per bit, linearly interpolate the two conditionals in probability space:

    Q(bit_i = 1 | prefix, ctx) = (1 - w) * P_byte(bit_i = 1 | prefix, ctx)
                                 + w * P_bit(bit_i = 1 | 16 previous bits, i)

    Q(byte | ctx) = prod_i Q(bit_i | prefix, ctx)

Each factor is a convex combination of two Bernoulli probabilities, so it lies
in [0, 1] and its two outcomes sum to 1. A product of eight such factors over
the complete binary tree of depth 8 assigns non-negative mass to each of the
256 leaves summing to 1, so ``Q`` is a proper byte distribution for every
``w`` in [0, 1]. ``w = 0`` recovers the byte model exactly and ``w = 1`` is
replacement by the bit model. :func:`refined_byte_distribution` builds the
whole vector for testing; the vectorised path only walks the true byte's
branch, which is all that cross entropy needs.

Gates
-----
A gate decides, per byte, whether to spend the eight extra sequential steps. It
reads the byte model's distribution only, never the target: every function here
that produces a gate signal or a refine mask takes distributions or signals and
no observed symbol.
"""
from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence

BITS_PER_BYTE = 8
BYTE_ALPHABET = 256
REFINE_WHEN = ("above", "below")
GATE_SIGNALS = ("entropy", "top_probability")

@dataclass(frozen=True)
class VariantSummary:
    """Quality and sequential-work summary of one gated variant."""

    name: str
    refined_fraction: float
    mean_steps_per_byte: float
    bits_per_byte: float

    @property
    def bits_per_bit(self) -> float:
        return self.bits_per_byte / BITS_PER_BYTE

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "refined_fraction": self.refined_fraction,
            "mean_steps_per_byte": self.mean_steps_per_byte,
            "bits_per_byte": self.bits_per_byte,
            "bits_per_bit": self.bits_per_bit,
        }

# -- gate signals (byte distribution only) ---------------------------------

def byte_entropy_bits(distributions: Any) -> Any:
    """Shannon entropy in bits of each row of a dense byte distribution."""
    np = _require_numpy()
    dense = np.asarray(distributions, dtype=np.float64)
    _check_dense(dense)
    safe = np.where(dense > 0.0, dense, 1.0)
    return -(dense * np.log2(safe)).sum(axis=1)

def top_probability(distributions: Any) -> Any:
    """Largest probability in each row of a dense byte distribution."""
    np = _require_numpy()
    dense = np.asarray(distributions, dtype=np.float64)
    _check_dense(dense)
    return dense.max(axis=1)

def refine_mask(signal: Any, threshold: float, *, refine_when: str) -> Any:
    """Boolean refine decision from a gate signal.

    ``refine_when="above"`` refines where ``signal > threshold`` (use with
    entropy), ``"below"`` where ``signal < threshold`` (use with the top
    probability). Both comparisons are strict, so a threshold beyond the range
    of the signal collapses to byte-only or to always-refine.
    """
    np = _require_numpy()
    if refine_when not in REFINE_WHEN:
        raise ValueError(f"refine_when must be one of {REFINE_WHEN}")
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError("signal must be one-dimensional")
    if refine_when == "above":
        return values > threshold
    return values < threshold

# -- byte-derived bit conditionals -----------------------------------------

def prefix_masses(distributions: Any) -> list[Any]:
    """Cumulative prefix masses of a dense byte distribution, level by level.

    Returns nine arrays; element ``i`` has shape ``(rows, 2 ** i)`` and holds
    the total mass of the bytes whose top ``i`` bits equal the column index.
    Level 0 is the total mass and level 8 is the distribution itself.
    """
    np = _require_numpy()
    dense = np.asarray(distributions, dtype=np.float64)
    _check_dense(dense)
    levels: list[Any] = [dense]
    current = dense
    for _ in range(BITS_PER_BYTE):
        current = current.reshape(current.shape[0], current.shape[1] // 2, 2).sum(axis=2)
        levels.append(current)
    levels.reverse()
    return levels

def byte_derived_bit_probabilities(distributions: Any, values: Any) -> Any:
    """``(rows, 8)`` probabilities the byte model gives to each true bit.

    Column ``i`` is ``P(bit_i = true bit | earlier bits of this byte, ctx)``
    obtained by marginalising the byte distribution. The product across a row
    is exactly the byte model's probability of the true byte.

    A prefix with zero mass cannot occur with additive smoothing; if one is
    supplied anyway the conditional is defined as 0.5 (uninformative) rather
    than raising, so the function stays total.
    """
    np = _require_numpy()
    dense = np.asarray(distributions, dtype=np.float64)
    targets = np.asarray(values, dtype=np.int64)
    _check_dense(dense)
    if targets.ndim != 1 or targets.size != dense.shape[0]:
        raise ValueError("values must be one-dimensional with one entry per row")
    if targets.size and (int(targets.min()) < 0 or int(targets.max()) >= BYTE_ALPHABET):
        raise ValueError("values must be in [0, 256)")
    levels = prefix_masses(dense)
    rows = np.arange(targets.size)
    out = np.empty((targets.size, BITS_PER_BYTE), dtype=np.float64)
    for position in range(BITS_PER_BYTE):
        numerator = levels[position + 1][rows, targets >> (BITS_PER_BYTE - 1 - position)]
        denominator = levels[position][rows, targets >> (BITS_PER_BYTE - position)]
        out[:, position] = np.where(denominator > 0.0, numerator / np.where(
            denominator > 0.0, denominator, 1.0), 0.5)
    return out

def mix_bit_probabilities(byte_derived: Any, bit_model: Any, weight: float) -> Any:
    """Linear interpolation of two conditionals for the same bit event."""
    np = _require_numpy()
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    first = np.asarray(byte_derived, dtype=np.float64)
    second = np.asarray(bit_model, dtype=np.float64)
    if first.shape != second.shape:
        raise ValueError("the two probability arrays must have the same shape")
    return (1.0 - weight) * first + weight * second

def losses_from_bit_probabilities(bit_probabilities: Any) -> Any:
    """Per-byte loss in bits from the eight true-bit conditionals."""
    np = _require_numpy()
    probabilities = np.asarray(bit_probabilities, dtype=np.float64)
    if probabilities.ndim != 2 or probabilities.shape[1] != BITS_PER_BYTE:
        raise ValueError("bit_probabilities must have shape (rows, 8)")
    if probabilities.size and float(probabilities.min()) <= 0.0:
        raise ValueError("bit probabilities must be > 0 to take a logarithm")
    return -np.log2(probabilities).sum(axis=1)

# -- gating, oracle and accounting -----------------------------------------

def gated_losses(byte_losses: Any, refined_losses: Any, mask: Any) -> Any:
    """Per-byte loss of a cascade that refines exactly where ``mask`` is true."""
    np = _require_numpy()
    cheap = np.asarray(byte_losses, dtype=np.float64)
    expensive = np.asarray(refined_losses, dtype=np.float64)
    decision = np.asarray(mask, dtype=bool)
    if not (cheap.shape == expensive.shape == decision.shape):
        raise ValueError("losses and mask must have the same shape")
    return np.where(decision, expensive, cheap)

def oracle_mask(byte_losses: Any, refined_losses: Any) -> Any:
    """Refine exactly where it lowers the loss. Not deployable: reads the target."""
    np = _require_numpy()
    cheap = np.asarray(byte_losses, dtype=np.float64)
    expensive = np.asarray(refined_losses, dtype=np.float64)
    if cheap.shape != expensive.shape:
        raise ValueError("losses must have the same shape")
    return expensive < cheap

def flag_entropy_bits(mask: Any) -> float:
    """Empirical entropy in bits of the refine/not-refine flag, per byte.

    The oracle gate is only honest if the cost of telling a decoder which
    branch was taken is counted. This is that cost under an ideal code for an
    independent flag with the observed refine rate.
    """
    np = _require_numpy()
    decision = np.asarray(mask, dtype=bool)
    if decision.size == 0:
        raise ValueError("mask must not be empty")
    fraction = float(decision.mean())
    if fraction in (0.0, 1.0):
        return 0.0
    return -(fraction * math.log2(fraction) + (1.0 - fraction) * math.log2(1.0 - fraction))

def mean_steps_per_byte(mask: Any, *, refine_steps: int = BITS_PER_BYTE) -> float:
    """Mean sequential prediction steps per byte: 1, plus 8 for a refined byte."""
    np = _require_numpy()
    decision = np.asarray(mask, dtype=bool)
    if decision.size == 0:
        raise ValueError("mask must not be empty")
    if refine_steps < 0:
        raise ValueError("refine_steps must be >= 0")
    return 1.0 + refine_steps * float(decision.mean())

def summarise(name: str, losses: Any, mask: Any, *, refine_steps: int = BITS_PER_BYTE) -> VariantSummary:
    np = _require_numpy()
    values = np.asarray(losses, dtype=np.float64)
    decision = np.asarray(mask, dtype=bool)
    if values.shape != decision.shape:
        raise ValueError("losses and mask must have the same shape")
    if values.size == 0:
        raise ValueError("cannot summarise an empty evaluation")
    return VariantSummary(
        name=name,
        refined_fraction=float(decision.mean()),
        mean_steps_per_byte=mean_steps_per_byte(decision, refine_steps=refine_steps),
        bits_per_byte=float(values.mean()),
    )

# -- benefit gate (bin the gate signal on validation) -----------------------

def quantile_bin_edges(signal: Any, bins: int) -> Any:
    """Interior quantile edges of a gate signal, for the benefit gate."""
    np = _require_numpy()
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("signal must be a non-empty one-dimensional array")
    if bins < 2:
        raise ValueError("bins must be >= 2")
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    return np.unique(np.quantile(values, quantiles))

def bin_indices(signal: Any, edges: Any) -> Any:
    np = _require_numpy()
    return np.searchsorted(np.asarray(edges, dtype=np.float64), np.asarray(signal, dtype=np.float64))

def mean_benefit_per_bin(
    signal: Any, edges: Any, byte_losses: Any, refined_losses: Any
) -> Any:
    """Mean loss reduction from refining, per bin of the gate signal.

    Estimated on validation only. Bins with no observations get a benefit of
    zero, which means "do not refine".
    """
    np = _require_numpy()
    indices = bin_indices(signal, edges)
    bins = int(np.asarray(edges).size) + 1
    cheap = np.asarray(byte_losses, dtype=np.float64)
    expensive = np.asarray(refined_losses, dtype=np.float64)
    if not (indices.shape == cheap.shape == expensive.shape):
        raise ValueError("signal and losses must have the same shape")
    counts = np.bincount(indices, minlength=bins).astype(np.float64)
    totals = np.bincount(indices, weights=cheap - expensive, minlength=bins)
    return np.where(counts > 0, totals / np.where(counts > 0, counts, 1.0), 0.0)

def benefit_gate_mask(
    signal: Any, edges: Any, benefits: Any, price_per_step: float, *, refine_steps: int = BITS_PER_BYTE
) -> Any:
    """Refine in the bins whose estimated benefit exceeds the price of the work."""
    np = _require_numpy()
    if price_per_step < 0.0:
        raise ValueError("price_per_step must be >= 0")
    chosen = np.asarray(benefits, dtype=np.float64) > price_per_step * refine_steps
    return chosen[bin_indices(signal, edges)]

# -- mixtures over one alphabet (step 2b) -----------------------------------
#
# Step 2 escalated across representations (byte to bit). Step 2b stays inside
# one representation and escalates model complexity instead, so the components
# are several distributions over the same alphabet. Two combination rules are
# used and they are deliberately different objects:
#
#   selection (a gate) picks exactly one component per symbol;
#   mixing    (a linear pool) averages the components per symbol.
#
# A linear pool ``Q(s) = sum_k w_k P_k(s)`` with ``w_k >= 0`` and ``sum_k w_k
# = 1`` is a proper distribution whenever every component is, because the sum
# over the alphabet is ``sum_k w_k * 1``. Cross entropy only needs the pooled
# probability of the observed symbol, which is the same linear combination of
# the components' probabilities of that symbol. The functions below therefore
# work on ``(rows, components)`` matrices of per-symbol probabilities and never
# build a dense 256-value matrix, which is what makes the many-component
# variants affordable.

MIXTURE_EM_ITERATIONS = 100
MIXTURE_EM_TOLERANCE = 1e-9
WEIGHT_FLOOR = 1e-6

def stack_component_probabilities(components: Sequence[Any]) -> Any:
    """``(rows, components)`` matrix from a sequence of per-symbol probabilities."""
    np = _require_numpy()
    if len(components) < 1:
        raise ValueError("at least one component is required")
    stacked = np.stack([np.asarray(part, dtype=np.float64) for part in components], axis=1)
    if stacked.ndim != 2:
        raise ValueError("each component must be a one-dimensional array")
    if stacked.shape[0] == 0:
        raise ValueError("components must not be empty")
    if float(stacked.min()) <= 0.0:
        raise ValueError("component probabilities must be > 0")
    return stacked

def check_weights(weights: Any, components: int) -> Any:
    np = _require_numpy()
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or values.size != components:
        raise ValueError("weights must be one-dimensional with one entry per component")
    if float(values.min()) < 0.0:
        raise ValueError("weights must be non-negative")
    total = float(values.sum())
    if not math.isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("weights must sum to 1")
    return values

def mixture_probabilities(component_probabilities: Any, weights: Any) -> Any:
    """Pooled probability of the observed symbol, one value per row."""
    np = _require_numpy()
    matrix = np.asarray(component_probabilities, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("component_probabilities must have shape (rows, components)")
    values = check_weights(weights, matrix.shape[1])
    return matrix @ values

def mixture_losses(component_probabilities: Any, weights: Any) -> Any:
    """Per-symbol loss in bits of the linear pool."""
    np = _require_numpy()
    return -np.log2(mixture_probabilities(component_probabilities, weights))

def fit_mixture_weights(
    component_probabilities: Any,
    *,
    iterations: int = MIXTURE_EM_ITERATIONS,
    tolerance: float = MIXTURE_EM_TOLERANCE,
) -> Any:
    """EM for the weights of a linear pool, maximising the data likelihood.

    Standard mixture EM with the components held fixed: the responsibility of
    component ``k`` for row ``i`` is ``w_k P_k(i) / sum_j w_j P_j(i)`` and the
    new weight is the mean responsibility. Each iteration cannot decrease the
    log likelihood, the weights stay on the simplex by construction, and the
    starting point is uniform, so the result is deterministic. It must only
    ever be run on the validation split.
    """
    np = _require_numpy()
    matrix = np.asarray(component_probabilities, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] == 0:
        raise ValueError("component_probabilities must have shape (rows, components)")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    count = matrix.shape[1]
    weights = np.full(count, 1.0 / count, dtype=np.float64)
    for _ in range(iterations):
        responsibilities = matrix * weights
        totals = responsibilities.sum(axis=1, keepdims=True)
        responsibilities /= np.where(totals > 0.0, totals, 1.0)
        updated = responsibilities.mean(axis=0)
        total = float(updated.sum())
        updated = updated / total if total > 0.0 else np.full(count, 1.0 / count)
        shift = float(np.abs(updated - weights).max())
        weights = updated
        if shift < tolerance:
            break
    return weights

def fit_binned_mixture_weights(
    component_probabilities: Any,
    bin_index: Any,
    bins: int,
    *,
    min_count: int = 1000,
    iterations: int = MIXTURE_EM_ITERATIONS,
) -> Any:
    """A ``(bins, components)`` weight table, one EM fit per bin.

    This is the "predict which predictor to trust" variant: the weight of each
    component depends on a cheap context signal instead of being one global
    vector. Bins with fewer than ``min_count`` observations fall back to the
    globally fitted weights, which bounds how much a sparsely populated bin can
    overfit. Fitted on validation only.
    """
    np = _require_numpy()
    matrix = np.asarray(component_probabilities, dtype=np.float64)
    indices = np.asarray(bin_index, dtype=np.int64)
    if matrix.ndim != 2:
        raise ValueError("component_probabilities must have shape (rows, components)")
    if indices.ndim != 1 or indices.size != matrix.shape[0]:
        raise ValueError("bin_index must have one entry per row")
    if bins < 1:
        raise ValueError("bins must be >= 1")
    if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= bins):
        raise ValueError("bin_index values must be in [0, bins)")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")
    global_weights = fit_mixture_weights(matrix, iterations=iterations)
    table = np.tile(global_weights, (bins, 1))
    for index in range(bins):
        rows = indices == index
        if int(rows.sum()) >= min_count:
            table[index] = fit_mixture_weights(matrix[rows], iterations=iterations)
    return table

def binned_mixture_losses(component_probabilities: Any, bin_index: Any, weight_table: Any) -> Any:
    """Per-symbol loss when each row uses its bin's weight vector."""
    np = _require_numpy()
    matrix = np.asarray(component_probabilities, dtype=np.float64)
    indices = np.asarray(bin_index, dtype=np.int64)
    table = np.asarray(weight_table, dtype=np.float64)
    if matrix.ndim != 2 or table.ndim != 2 or table.shape[1] != matrix.shape[1]:
        raise ValueError("weight_table must have shape (bins, components)")
    if indices.ndim != 1 or indices.size != matrix.shape[0]:
        raise ValueError("bin_index must have one entry per row")
    if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= table.shape[0]):
        raise ValueError("bin_index values must be in [0, bins)")
    return -np.log2((matrix * table[indices]).sum(axis=1))

def mean_lookups_per_byte(mask: Any, *, base_lookups: int = 1, extra_lookups: int = 1) -> float:
    """Mean model lookups per byte for a cascade that escalates where ``mask``.

    Step 2 counted sequential steps, which cannot separate two byte models:
    both are one step. Within one representation the discriminating cost is how
    many model tables are consulted.
    """
    np = _require_numpy()
    decision = np.asarray(mask, dtype=bool)
    if decision.size == 0:
        raise ValueError("mask must not be empty")
    if base_lookups < 0 or extra_lookups < 0:
        raise ValueError("lookup counts must be >= 0")
    return float(base_lookups) + float(extra_lookups) * float(decision.mean())

# -- pure-Python reference --------------------------------------------------

def refined_byte_distribution(
    byte_probabilities: Sequence[float],
    bit_model_probability: Callable[[tuple[int, ...]], float],
    weight: float,
) -> list[float]:
    """Full 256-value refined distribution. Reference implementation.

    ``bit_model_probability(prefix)`` returns the expensive model's
    ``P(next bit = 1)`` given the earlier bits of this byte; the position
    within the byte is ``len(prefix)``. Deliberately unvectorised: the
    benchmark only ever needs the true byte's branch, so this exists to make
    the normalisation claim testable.
    """
    if len(byte_probabilities) != BYTE_ALPHABET:
        raise ValueError("byte_probabilities must have 256 entries")
    if not 0.0 <= weight <= 1.0:
        raise ValueError("weight must be in [0, 1]")
    masses = [float(value) for value in byte_probabilities]
    if any(value < 0.0 for value in masses):
        raise ValueError("byte_probabilities must be non-negative")
    if not math.isclose(sum(masses), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("byte_probabilities must sum to 1")
    result = [0.0] * BYTE_ALPHABET
    stack: list[tuple[tuple[int, ...], int, int, float]] = [((), 0, BYTE_ALPHABET, 1.0)]
    while stack:
        prefix, low, size, path = stack.pop()
        if size == 1:
            result[low] = path
            continue
        half = size // 2
        upper = sum(masses[low + half : low + size])
        total = sum(masses[low : low + size])
        byte_one = upper / total if total > 0.0 else 0.5
        model_one = float(bit_model_probability(prefix))
        if not 0.0 <= model_one <= 1.0:
            raise ValueError("bit_model_probability must return a value in [0, 1]")
        one = (1.0 - weight) * byte_one + weight * model_one
        stack.append((prefix + (0,), low, half, path * (1.0 - one)))
        stack.append((prefix + (1,), low + half, half, path * one))
    return result

def mixed_distribution(
    components: Sequence[Sequence[float]], weights: Sequence[float]
) -> list[float]:
    """Full linear pool of several distributions. Pure-Python reference.

    Deliberately unvectorised. It exists so that the normalisation claim (a
    linear pool of proper distributions is a proper distribution) and the
    agreement between the numpy path and a plain loop are testable.
    """
    if len(components) == 0:
        raise ValueError("at least one component is required")
    if len(weights) != len(components):
        raise ValueError("one weight per component is required")
    if any(weight < 0.0 for weight in weights):
        raise ValueError("weights must be non-negative")
    if not math.isclose(sum(weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("weights must sum to 1")
    size = len(components[0])
    for component in components:
        if len(component) != size:
            raise ValueError("all components must be over the same alphabet")
        if any(value < 0.0 for value in component):
            raise ValueError("component probabilities must be non-negative")
        if not math.isclose(sum(component), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("each component must sum to 1")
    return [
        sum(weight * component[symbol] for weight, component in zip(weights, components))
        for symbol in range(size)
    ]

# -- helpers ----------------------------------------------------------------

def _check_dense(dense: Any) -> None:
    if dense.ndim != 2 or dense.shape[1] != BYTE_ALPHABET:
        raise ValueError("distributions must have shape (rows, 256)")
    if dense.shape[0] == 0:
        raise ValueError("distributions must have at least one row")

def _require_numpy() -> Any:
    try:
        import numpy
    except ImportError as error:
        raise ValueError("tinyai.hierarchy requires numpy, which is not importable") from error
    return numpy
