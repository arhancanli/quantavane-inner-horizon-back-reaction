# The quantum energy flux at the inner horizon of a charged black hole that settles down, and its back-reaction

**Arhan Canli** (Quantavane). Preprint, version 1.0, 31 December 2026: [`paper/main.pdf`](paper/main.pdf). Not peer reviewed.

## The question
A charged black hole has a second horizon in its interior. Beyond it the past no longer determines the future. On a fixed charged hole with positive cosmological constant a quantum field sends an energy flux through this inner horizon that grows like C/V², where V is the distance to the horizon along an infalling light ray. This was found by Stefan Hollands, Robert Wald and Jochen Zahn. The number C does not depend on the state of the field.

Real holes are not fixed. They change, and at best they settle down. Is the number C still the same? And what does the flux do to the space-time?

## What is assumed
- One free scalar field with mass m > 0 and minimal coupling. Its state is any Hadamard state and need not be symmetric.
- The space-time is spherically symmetric, and the cosmological constant is positive.
- At late times the metric approaches a static charged hole at a rate that is integrable in time.
- Near the inner horizon the deviation from the static hole is smooth up to a part of size |V|^β with β > 1, and each further derivative costs at most a factor 1/|V| (*conormal* bounds).
- The results on back-reaction **assume** that solutions of the semiclassical Einstein equation with these properties exist. This is not proved.
- For static holes other than the Reissner–Nordström–de Sitter hole the existence of the Unruh state is assumed.

## The results
1. **The flux is stable (main theorem).** In every Hadamard state T_VV = (K/κ²) (r₋/r)² (1 + o(1)) / V² at the inner horizon. K belongs to the Unruh state on the static hole, κ is the surface gravity of its inner horizon, r₋ its radius, and r the radius of the changing horizon. No decay rate beyond "integrable in time" is needed.
2. **Back-reaction.** Let K ≠ 0. A metric that solves one component of the semiclassical Einstein equation, exactly or approximately, with or without classical matter, cannot have the assumed regularity up to the inner horizon if ħ is small. The regularity ends at some |V| ≥ c (ħ|K|)^(1/β).
3. **Holes that settle down for ever.** For fixed ħ a hole can approach a static hole with a smooth inner horizon only if its two outer horizons have the same temperature and K = 0. If the temperatures differ, this is trivial, because the hole then gains or loses mass all the time. Published figures suggest that K = 0 does occur at equal temperatures for some mass of the field.
4. **First-order response.** If K ≠ 0, the first-order change of the metric does not have square integrable first derivatives at the inner horizon, in any coordinates.

## How large is the effect?
Small. For a sample hole and bounded curvature (β = 2) result 2 concerns about the **last half Planck time** before a falling body crosses the horizon, however large the hole is. Whether the semiclassical equation is valid there is not known. For holes very close to the maximal charge this time is much longer than the Planck time. Result 1 is a statement on quantum fields on a given space-time and does not depend on this question.

## What was known
- **The flux on a fixed hole:** **Stefan Hollands**, **Robert Wald** and **Jochen Zahn** ([1912.06047](https://arxiv.org/abs/1912.06047)), who also remark what it should do to the geometry; **Peter Hintz** and **Christiane Klein** ([2310.19655](https://arxiv.org/abs/2310.19655)) for every positive spectral gap, also for rotating holes; numbers by Hollands, Klein and Zahn ([2006.10991](https://arxiv.org/abs/2006.10991)).
- **States approach the Unruh state:** **Samuel Gralla**, **Morifumi Mizuno** and **Sepehr Salamat** ([2612.17146](https://arxiv.org/abs/2612.17146)) for a massless field on a fixed Schwarzschild hole, with a method of Klaus Fredenhagen and Rudolf Haag.
- **Back-reaction:** **Tyler McMaken** ([2405.13221](https://arxiv.org/abs/2405.13221)) gives the same distance scale for rotating holes as an order of magnitude.
- **Tianyu Chen** (The University of Texas at Austin), entry of 29 December 2026 in [Physics Commons](https://github.com/OpenRSI-Foundation/physics-commons/issues/12948): on a static background and in first order in ħ, the metric cannot be twice continuously differentiable across the inner horizon if C ≠ 0; and formal solutions with logarithms for the equation with fourth-order terms. This overlaps with results 2 and 4.
- **The comparison state:** the idea is due to Hollands, Wald and Zahn. The state used in the proof exists by a theorem of **Ko Sanders** ([1310.5537](https://arxiv.org/abs/1310.5537), Theorem 5.3).

More references are in the paper. The search for earlier work was limited. We make no claim of priority.

## What is not shown
- Rotating holes, zero cosmological constant, massless fields, other couplings, metrics without spherical symmetry.
- The existence of solutions of the semiclassical Einstein equation.
- What replaces the inner horizon.
- Continuations of low regularity are not excluded. For β = 1 the argument stops, for a reason that is explained in the paper.
- Nothing is said on whether determinism holds or whether strong cosmic censorship is true. Conjecture 9 of Benito Juárez-Aubry ([2305.01617](https://arxiv.org/abs/2305.01617)) is not decided.

## Program
The proofs are by hand. The program tests formulas and one model computation, not the estimates. Each of its eight checks has a control, which it has to reject.

- `programs/check_formulas.py` (numpy, mpmath): the wave operator and the curvature component R_vv from the definitions, the static case, the derivative of the surface gravities at equal temperatures, the numbers for the sample hole, the size of R_vv for a metric of the class, the two-dimensional limit, and one partial wave on a hole that settles down.

Python 3.9 or newer, numpy 1.25 or newer.

    cd programs
    ./run_and_check.sh python3 check_formulas.py

AI tools were used for assistance in all parts of this work. The author takes responsibility for the content.

## Licence
Text: CC BY 4.0 (`LICENSE`). Programs: MIT (`LICENSE-CODE`).
