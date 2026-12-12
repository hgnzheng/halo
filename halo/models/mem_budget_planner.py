"""Select Nemotron activation caches from per-layer costs in bytes and replay times in microseconds."""


def choose_modes(candidates, budget, quantum=32 << 20):
    """Maximize the sum of savings with one choice per layer, rounding each byte cost up."""
    states = {0: (0, ())}
    for options in candidates:
        nxt = {}
        for used, (score, choices) in states.items():
            for mode, cost, gain in options:
                charge = used + (cost + quantum - 1) // quantum
                if charge <= budget // quantum and (charge not in nxt or score + gain > nxt[charge][0]):
                    nxt[charge] = (score + gain, choices + (mode,))
        states = nxt
    return max(states.values(), key=lambda x: x[0])[1]


def hybrid_modes(shape, kinds, candidates, budget):
    """Prefer complete Mamba and FlashAttention blocks, then minimize measured recompute time.

    Mode 4 runs without a checkpoint frame. Expert layers always need their scoped DeepEP replay.
    Modes 2 and 3 pay for the expert intermediates at the full configured token count.
    """
    batch, length = shape
    if budget < 0 or batch <= 0 or length <= 0:
        raise ValueError("Expected a nonnegative byte budget and positive batch and sequence length")

    # One extra fully resident block outweighs any possible difference in replay savings.
    priority = 1 + sum(max(gain for _, _, gain in options) for options in candidates)
    filtered = []
    for kind, options in zip(kinds, candidates, strict=True):
        if kind == "expert":
            filtered.append([(m, cost, gain) for m, cost, gain in options if m <= 3])
        elif kind in ("mamba", "attention"):
            # Allow for saved tensors beyond the projection, state and residual estimates.
            # Mode 4 keeps the full autograd graph until backward.
            filtered.append(
                [
                    (m, 2 * cost, priority + gain) if m == 4 else (m, cost, gain)
                    for m, cost, gain in options
                    if m == 0 or gain > 0
                ]
            )
        else:
            raise ValueError(f"Unknown Nemotron layer kind {kind!r}")
    return choose_modes(filtered, budget)
