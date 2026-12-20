# Technical review of TR-LEO-HDFDD-2026-01, version 1.0

**Revision status.** [Version 1.1](main.pdf) addresses this review. The historical findings below refer to the original code and results. The revised comparison checks the starting matrices and ACK assignments, measures comparable decision times, distinguishes service from timing, and regenerates results from validated CSVs. The pricing experiment now generates its own epoch grid. Sections 2–4 and Appendix A correct the model, units and complexity. Sections 6–8 report the new experiments and delimit the assumptions about control resources, advance planning and fractional-cycle gaps.

**Original recommendation — revise before circulation.** The stored results support 6,567.03 Mbit/s and 125/125 admitted epochs for this simulated pass. Three issues affect how readers can reproduce and interpret those results.

## Priority findings

### 1. The documented reproduction sequence fails and empties a results file

[Section 5.3](sections/reproducibility.tex#L44) and [the script](../reproduce_all.sh#L28) regenerate `full_pass_313.csv` with only `cold_service` rows. [Pricing](../run_large_pass_pricing.py#L149) selects only `min_service` rows. It opens `large_pass_pricing_bounds.csv` for writing and indexes `rows[0]`. I reproduced the resulting `IndexError` and zero-byte output in a temporary directory using the 125 cold-service rows. Running pricing alone against the existing mixed-method CSV hides the problem.

Read epoch metadata from the cold-service rows or generate the epoch grid directly. Check for all five expected epochs before opening the output. Add a clean-directory test. The LaTeX tables contain literal numbers, so rebuilding with new plots can leave old table values in place. Generate or validate the tables against the CSVs during the build.

### 2. The 3.59% full-arc gain combines two policy changes

[Section 6.3](sections/experiments.tex#L30) describes a no-exchange ablation. [The runner](../run_large_pass_experiment.py#L195) tries both direction orders for the no-exchange method. The final method starts DL-first and tries UL-first only if admission fails. The no-exchange method selected UL-first in **67 of 125 epochs**. The final method verified two candidates in every epoch, including the exchange candidate, so it never made that second construction.

Keep 3.59% as a comparison between policies. To isolate exchange, start both runs from the same verified schedule and apply the same transition accounting. Also qualify the [weakest-service claim](sections/experiments.tex#L111). At +75 s the weakest beam falls from 47.85% to 45.62%. Across the full arc the final policy has lower minimum service in 71 epochs, while meeting the floor throughout.

### 3. The latency measurements cover different work

| Experiment | What the recorded time covers |
| --- | --- |
| [Budgeted full pass](../run_large_pass_experiment.py#L225) | Solve plus transition includes geometry, verification and scoring. The final policy met all 125 limits with a 962.04 ms maximum. |
| [Stronger full-pass baselines](../run_large_pass_experiment.py#L151) | The timer omits geometry and scoring. |
| [Representative and sensitivity runs](../run_sensitivity_experiments.py#L275) | Two-start time is estimated as half of four-start time. Baseline timings exclude candidate selection checks. Final verification can run past the search deadline. |

**9 of 60** final sensitivity runs exceeded 1,000 ms, all at zenith, including 1,015.9 ms in the base case. Use the same timing boundaries for all methods and report deadline misses separately from service admission.

Specify when the next epoch's inputs become available. The transition can suppress data in the previous cycle. Epoch 1 took 523.4 ms to plan, while epoch 0 lasted 480 ms. Explain the required lookahead or precommitted exit drain before drawing conclusions about online execution.

## Mathematical and modeling corrections

### 4. Use consistent cycle and epoch units

[Section 3](sections/formulation.tex#L5) defines demand per cycle. [Section 6.1](sections/experiments.tex#L12) divides epoch delivery by one cycle of demand. Use `N_m × (D_DL + D_UL)` as the denominator, including silent cycles, or define cycle-average delivery. [The accounting code](../run_full_pass_experiment.py#L86) already uses the full denominator. The full-pass runner checks projected and realized service separately from the steady verifier.

[Appendix A.3](sections/appendix_derivations.tex#L44) should divide the LP objective in kbit per cycle by the **cycle duration** in ms to obtain Mbit/s. Dividing by epoch duration understates the bound by a factor of 100 in regular epochs. [The code](../run_large_pass_experiment.py#L339) uses the correct conversion.

The bound equals eligible demand within 0.000001 Mbit/s in 118 of 125 epochs. Its weighted mean of 7,190.81 Mbit/s is just 0.52 Mbit/s below eligible demand. Report that alongside 91.33% to show how little the relaxation tightens the demand ceiling.

### 5. Specify what the channel model permits

The [introduction](sections/introduction.tex#L48) puts the pair inside 5 ms. [C8](sections/formulation.tex#L68) restricts only the SSB to that window. At zenith 282 of 313 beams require at least 40 slots of separation, so both events cannot fit in the first 40 slots. Say that PRACH follows later in the same cycle.

C5 and C6 allow control on any illuminated slot. In a reconstructed zenith DL-first candidate before exchange (epoch 62, seed 104), 380 of 4,301 ACK assignments used PRACH slots and 3,607 used PUSCH slots. For 41 PUSCH transmissions the only available DCI anchors were SSB slots. Explain the assumed multiplexing and payload cost. If those slots cannot supply the modeled control capacity, introduce explicit eligibility masks and rerun the comparisons.

### 6. Align the algorithm description and complexity with the implementation

* [Section 4.3](sections/algorithms.tex#L56) omits the quota-stage urgency factor. [The implementation](../heuristic_solver.py#L875) multiplies marginal gain by the square of `max(0.05, 1 − delivered/target)` during quota filling. The new-anchor penalty applies during residual filling. Show both branches and the slot-first loop order.
* [Section 6.5](sections/experiments.tex#L90) calls the baselines external and labels one ALNS. [The local implementation](../run_sensitivity_experiments.py#L123) uses fixed random choices of pivot rule and burst length. Describe it as in-house randomized large-neighborhood search or document the adaptation mechanism. The [original adaptive method](https://ideas.repec.org/a/inm/ortrsc/v40y2006i4p455-472.html) adjusts operator use according to performance.
* [Section 3.5](sections/formulation.tex#L164) overcounts rows. The zenith scenario gives 315,040 C4 rows and 100,160 C6 rows. The 400,640 ACK edges are variables. [Section 4.8](sections/algorithms.tex#L154) omits dense interference work. Insertion updates a length-B vector, removal can rescan the active set, and [verification](../verifier.py#L190) multiplies a B × B matrix by a B × T matrix.
* [Section 6.8](sections/experiments.tex#L178) checks boundary feasibility. The [epoch accounting](../run_full_pass_experiment.py#L89) rejects non-cycle-aligned silence. Keep the 53–55 slot result scoped to boundary checks until cycle alignment, net service and delivered bits are evaluated for that mode.
* [References 2 and 3](sections/references.tex#L9) list 2024 and 2025. [ETSI lists both cited versions in September 2026](https://portal.etsi.org/Portal_Pub/APNProcPub.asp?ACTION_TYPE_NB=PU&FROM_DD=21&FROM_MM=Sep&FROM_YYYY=2026&REAL_FROM_DD=21&REAL_FROM_MM=Sep&REAL_FROM_YYYY=2026&REAL_TO_DD=27&REAL_TO_MM=Sep&REAL_TO_YYYY=2026&TB_KEY=3GPP&TB_KEY=3GPP+RAN&TO_DD=27&TO_MM=Sep&TO_YYYY=2026). Verify the intended editions and cite the clauses supporting the timing assumptions.

## Verification scope

I checked the PDF, LaTeX, code and saved CSVs. I recomputed full-pass aggregates, reran all 125 airtime LPs and all 27 tests, and reproduced the 611.76 and 851.56 Mbit/s small-instance optima. The 1.00-load MILP again timed out after five seconds, with a different incumbent of 909.99 Mbit/s. The bundled environment points to an unavailable Homebrew interpreter, so these checks used system Python 3.14.4. I did not rerun the full 313-beam scheduling sweep or audit every reference. The original report and experiment outputs were left unchanged.
