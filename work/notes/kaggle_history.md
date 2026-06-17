# Kaggle verdict history (mined from submission log, 2026-06-08/09)

Baseline chain: canon 6352.91 → ... → best 6358.85 (ref 53514931, LOST locally).

## Verified KEEP yesterday (public score rose)
- task157 galaxy2025 net: **+3.22** (the big one)
- tasks 034+157+191+251 opt-sweep (fp16/golf variants): +1.32
- task191 octavio net: +0.31
- task064: scalar-marker +0.16, then direct-u8 variant +0.06 more
- task201: direct-frame +0.18, then fp16 +0.03
- task004 crop19: +0.14
- "manual-gate-low-end-t157-133-255": +0.20 (some small low-end manual nets)
- "v2-small-exact-batch-39": +0.16 (39 tiny exact swaps → tiny net gain ⇒ most public
  small swaps barely matter)
- "exact-compress-tiny": +0.02

## Verified REJECT yesterday (score DROPPED — hidden-set overfits; do NOT re-adopt
## the same-source nets without isolated verification)
- task025 exact-compress variant: −13.5
- task370 svanikkolli: −13.4
- task204 kojimar5800: −16.5
- tasks 153/175 (kojimar5800): ~−40 with 204; "public-nonwall-153-175-191" −11.8 ⇒ 153/175 bad
- tasks 076/096 (highwall, even split test): −30
- tasks 233/255 (highwall): −45.8
- "public-best-29-gate" (29 public swaps at once): **−122.5** ⇒ blind public batches are toxic;
  bisect or isolate walls ALWAYS.

## Implications for today
- Re-adopting galaxy-157, octavio-191, 064/201/004/034/251 lineage = recovers ~+5.9.
- Treat 025, 076, 096, 133(?), 153, 175, 204, 233, 255, 370 as KNOWN-BAD-PRONE: isolated
  gates only, never inside a big batch. (133 appeared in a KEEP batch via manual low-end net —
  source matters.)
