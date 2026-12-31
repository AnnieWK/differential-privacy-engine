# Derivations and proofs

Short derivations for every guarantee this engine relies on. Notation follows
Dwork & Roth, *The Algorithmic Foundations of Differential Privacy* (2014)
("D&R"). **Work through each one yourself before an interview** - the steps are
short, and they are the questions you will be asked.

## 0. Definitions

* **Neighbouring datasets** `x ~ y`: `y` is `x` with one record added or removed.
* **(ε, δ)-DP**: a randomised mechanism `M` is (ε, δ)-DP if for all neighbours
  `x ~ y` and all measurable output sets `S`:
  `P[M(x) ∈ S] ≤ e^ε · P[M(y) ∈ S] + δ`. Pure ε-DP is δ = 0.
* **Sensitivity** of `f` under this neighbouring relation:
  `Δ₁ = max ‖f(x) − f(y)‖₁`, `Δ₂ = max ‖f(x) − f(y)‖₂`.

## 1. Post-processing

If `M` is (ε, δ)-DP and `g` is any (possibly randomised) function that does
not touch the data, then `g ∘ M` is (ε, δ)-DP.

*Proof (deterministic g).* For an output set `T`, let `S = g⁻¹(T)`. Then
`P[g(M(x)) ∈ T] = P[M(x) ∈ S] ≤ e^ε P[M(y) ∈ S] + δ = e^ε P[g(M(y)) ∈ T] + δ`.
A randomised `g` is a mixture of deterministic functions, and the inequality
is preserved under mixtures. ∎

*Used for:* clamping a noisy mean into `[lower, upper]`, flooring the noisy
count at 1, clamping histogram counts at 0.

## 2. Laplace mechanism is ε-DP

`M(x) = f(x) + (Z₁, …, Z_d)`, with `Z_i ~ Lap(Δ₁/ε)` i.i.d.

Density of the output at `o`: `p_x(o) = Π_i (ε / 2Δ₁) · exp(−ε |o_i − f(x)_i| / Δ₁)`.

For neighbours `x ~ y`:

```
p_x(o) / p_y(o) = Π_i exp( ε (|o_i − f(y)_i| − |o_i − f(x)_i|) / Δ₁ )
                ≤ Π_i exp( ε |f(x)_i − f(y)_i| / Δ₁ )        (triangle inequality)
                = exp( ε ‖f(x) − f(y)‖₁ / Δ₁ )
                ≤ e^ε                                         (definition of Δ₁)
```

Integrating the density bound over any set `S` gives
`P[M(x) ∈ S] ≤ e^ε P[M(y) ∈ S]`. ∎

## 3. Gaussian mechanism is (ε, δ)-DP

`M(x) = f(x) + Z`, `Z ~ N(0, σ² I)`, with
`σ = Δ₂ · sqrt(2 ln(1.25/δ)) / ε` and `0 < ε < 1`.

**Step 1 - privacy loss.** Write `o = f(x) + z` and `d = f(x) − f(y)`. Then

```
ℓ(o) = ln p_x(o)/p_y(o) = ( ‖z + d‖² − ‖z‖² ) / (2σ²) = ( 2 z·d + ‖d‖² ) / (2σ²).
```

Since `z·d ~ N(0, σ²‖d‖²)`, the loss is Gaussian:
`ℓ ~ N(η, 2η)` with `η = ‖d‖² / (2σ²)`.

**Step 2 - tail bound implies (ε, δ)-DP.** Let `B = {o : ℓ(o) > ε}`. For any `S`:

```
P[M(x) ∈ S] ≤ P[M(x) ∈ S \ B] + P[M(x) ∈ B]
            ≤ e^ε P[M(y) ∈ S \ B] + P[ℓ > ε]
            ≤ e^ε P[M(y) ∈ S] + P[ℓ > ε].
```

So it is enough to show `P[ℓ > ε] ≤ δ`.

**Step 3 - choose σ.** Take the worst case `‖d‖ = Δ₂`. Then
`P[ℓ > ε] = P[N(0,1) > εσ/Δ₂ − Δ₂/(2σ)]`. Bounding this Gaussian tail with
`P[N(0,1) > t] ≤ e^{−t²/2} / (t√(2π))` and simplifying shows the stated σ
makes it at most δ when `ε < 1`. The algebra of this last step is D&R,
Appendix A, Theorem A.1 - **write it out yourself**; I have deliberately not
reproduced it here. ∎ (given that final step)

*Why ε < 1:* the simplification in step 3 uses `ε < 1`, which is why
`gaussian_sigma` rejects larger ε.

## 4. Sensitivities used by the queries

* **Count.** Adding/removing a record changes the count by exactly 1, so `Δ₁ = 1`.
* **Clipped sum.** Values are clipped to `[lo, hi]` first. A record contributes
  `c ∈ [lo, hi]`, so adding/removing it changes the sum by `|c| ≤ max(|lo|, |hi|)`.
  Hence `Δ₁ = max(|lo|, |hi|)`. (Clipping is what makes this finite.)
* **Histogram over fixed public bins.** One record lies in exactly one bin, so
  one count changes by 1 and the others by 0: `Δ₁ = Δ₂ = 1`. By section 2 the
  whole vector, with `Lap(1/ε)` noise per bin, is ε-DP - not ε per bin. (This is
  "parallel composition" because the bins are disjoint.) The bins must be public:
  if the list of bins depended on the data, the list itself would leak.
* **Mean.** There is no good direct sensitivity. `dp_mean` releases a noisy sum
  at ε/2 and a noisy count at ε/2 (section 5 gives total ε) and divides them;
  the division and clamp are post-processing (section 1).

## 5. Composition

**Basic composition (pure DP).** Let `M₁` be ε₁-DP and `M₂(·; a)` be ε₂-DP for
every fixed first output `a` (adaptive choice). For neighbours `x ~ y`:

```
P[(M₁, M₂) = (a, b)] = P[M₁(x) = a] · P[M₂(x; a) = b]
                     ≤ e^{ε₁} P[M₁(y) = a] · e^{ε₂} P[M₂(y; a) = b].
```

so the pair is `(ε₁ + ε₂)`-DP (write with densities, then integrate over sets).
Induction gives `Σ ε_i` for k queries. With δ's the same argument gives
`Σ δ_i` (D&R Theorem 3.16).

**Advanced composition.** For k adaptive (ε, δ)-DP queries and any δ' > 0 the
composition is `(ε', kδ + δ')`-DP with
`ε' = sqrt(2k ln(1/δ')) · ε + k ε (e^ε − 1)` (D&R Theorem 3.20; Dwork,
Rothblum & Vadhan 2010). *Intuition:* the privacy losses of the k queries are
roughly independent with mean ≈ ε² and magnitude ≤ ε, so their sum
concentrates around `kε²` with fluctuation `ε √k` (Azuma). That gives
`√k` growth in place of `k`. The proof is in D&R section 3.5 - **read it**.

`ε'` beats `kε` only when `k` is large and ε is small
(`tests/test_accountant_engine_attacks.py` checks both directions).

## 6. What a membership-inference attacker can achieve

Fix neighbours `x` (target absent) and `y` (target present). An attacker
sees `M(·)` and runs a test with false-positive rate `α` (says "member" when
absent) and true-positive rate `β`. If `M` is ε-DP then
`β ≤ e^ε α` and `1 − α ≤ e^ε (1 − β)`.

Maximise advantage `β − α` subject to both: the two constraints meet where
`α = 1/(e^ε + 1)`, `β = e^ε/(e^ε + 1)`, so

```
advantage = β − α ≤ (e^ε − 1)/(e^ε + 1) = tanh(ε/2).
```

**Exact value for one Laplace query.** Scale `b = Δ/ε`, true shift `d` between
worlds, midpoint threshold. Then `α = ½ e^{−d/(2b)}`, `β = 1 − α`, so
`advantage = 1 − e^{−d/(2b)}`. With `d = Δ` (target at the clipping bound) this
is `1 − e^{−ε/2}`, below the DP bound `tanh(ε/2)`. For one Gaussian query with
shift `d`, `advantage = erf(d / (2σ√2))`. `src/dp_engine/attacks.py` measures
these empirically and `tests/` checks they agree with the formulas.
