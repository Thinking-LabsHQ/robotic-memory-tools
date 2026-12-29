# robotic-memory-tools

The consolidation, calibration and verification machinery for weight-space memory.
Companion to [visitor-runtime](https://github.com/Thinking-LabsHQ/visitor-runtime),
which performs the writes — these tools consolidate, merge, calibrate and validate
what was written.

## The pipeline

```mermaid
flowchart TD
    W[Raw write from visitor-runtime] --> C[Consolidation]
    C -->|sparsify to measured density| C2[Renormalize]
    C2 --> V[Behavioral verification]
    V -->|too weak: silent recall| UP[Rescale up]
    V -->|too strong: generation loops| DN[Rescale down]
    V -->|flooding: cross-contamination| MG[Margin adjustment]
    UP --> V
    DN --> V
    MG --> V
    V -->|clean recall + controls intact| M[Ensemble merge]
    M --> E[Validated multi-fact artifact]
```

## The calibration problem

A memory written into weights must be strong enough to fire when its question is
asked, weak enough not to hijack generation, and shaped so it does not interfere
with sibling memories. The window is narrow and fact-dependent: proper nouns
tolerate far higher strengths than common-word values, and facts competing with
strong base-model priors need margin. Hand-tuning each fact does not scale — so
nothing here is hand-tuned.

```mermaid
flowchart LR
    subgraph write-verify loop
        A[write] --> B[serve]
        B --> C{measure}
        C -->|silent| D[rescale up]
        C -->|loops| E[rescale down]
        C -->|clean hit| F[commit]
        D --> B
        E --> B
    end
```

The loop measures more than recall: loop detection (n-gram repetition), sibling
flooding (does this memory contaminate other questions?), control integrity
(France, arithmetic, identity — the base model must be untouched). Every failure
mode maps to a specific correction; the search converges in a handful of iterations.

## Competitive margins across an ensemble

Memories sharing question geometry compete. `merge_ensemble.py` merges per-fact artifacts
into one GGUF at calibrated per-fact scales; the automated margin search iterates
scale configurations, scores behaviorally, and keeps the best — the process that
produced the validated six-fact ensemble without human tuning.

## Lateral inhibition

`lateral_inhibit.py` implements competitive readout directly in the weights: pairwise
negative cross-couplings between memory value directions in the FFN down columns.
When one memory fires strongly, it actively suppresses the injection of its
competitors — winner-take-all selection emerging from fixed inhibitory weights,
the cortical lateral-inhibition mechanism copied into the artifact.

Measured results at seven facts:

| eps | outcome |
|---|---|
| 0.50 | extinction — mutual suppression overwhelms everything |
| 0.10 | zero cross-contamination in the entire battery — first time ever measured at 7 facts |
| 0.05 | contamination returns — too weak |

## Contents

| File | Role |
|---|---|
| `repair_loop.py` | write-verify-repair loop, rescaling, sparsification, byte-level strength measurement |
| `merge_ensemble.py` | N-fact ensemble merge at calibrated scales |
| `lateral_inhibit.py` | lateral inhibition in the weights |
| `validate_ensemble.py` | production validation battery: 14-question transcript test |

## Usage

Each tool is a standalone script operating on GGUF artifacts produced by the
visitor-runtime write machinery:

```
python3 validate_ensemble.py <model.gguf> [port] [outfile]   # scored 14-question transcript test
python3 repair_loop.py                                        # write-verify-repair consolidation cycle
python3 lateral_inhibit.py                                    # apply lateral inhibition to an artifact
python3 merge_ensemble.py                                     # merge per-fact solos into one ensemble
```

`merge_ensemble.py` and `repair_loop.py` share machinery: the merge imports the
repair loop's calibration and tensor-index helpers, so run them from the
repository root.

## License

MIT. Built by ThinkingLabs.
