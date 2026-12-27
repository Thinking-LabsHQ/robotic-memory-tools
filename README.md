# robotic-memory-tools

The consolidation, calibration and verification machinery for weight-space memory.
Companion to visitor-runtime (which performs the writes); these tools consolidate,
merge, calibrate and validate what was written.

## Contents

- `repairloop.py` — the write-verify-repair loop: behavioral recall verification,
  loop detection, sibling-flooding detection, controls (general knowledge, math,
  identity), row scaling with sparsification and renormalization, auto-calibrated
  write recipes derived from measured byte-level strength
- `rlmergeN.py` — N-fact ensemble merge: combines per-fact written artifacts into
  a single GGUF with calibrated per-fact scales
- `inhibit2.py` — lateral inhibition in the weights: pairwise negative
  cross-couplings between memory value directions, implementing winner-take-all
  competitive readout (cortical lateral inhibition copied into the FFN down columns)
- `final14q.py` — production validation battery: 14-question behavioral transcript
  test over a booted artifact

## Method

The loop is fully autonomous: write, verify behaviorally, measure failure mode
(too weak / flooding / mixed), rescale, re-verify. No human judgment in the
calibration path — the same machinery that converged the validated six-fact
ensemble competitive margins.

## License

MIT. Built by ThinkingLabs.
