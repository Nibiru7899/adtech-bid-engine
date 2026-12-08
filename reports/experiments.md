# Experiments

## E1: trained on `conversion` (vs `attribution`)

ΔNE (variant − champion) = 0.076117 [0.075064, 0.076823] (paired bootstrap over test days; positive = champion better).
ΔEU (champion − variant, σ=1.0) = 20.61 [19.49, 21.73] (range excluding 0 = a real difference; positive = champion earns more).

## E2: production-realistic training (vs oracle)

ΔNE (variant − champion) = 0.015024 [0.013917, 0.016009] (paired bootstrap over test days; positive = champion better).
ΔEU (champion − variant, σ=1.0) = 14.16 [13.19, 15.76] (range excluding 0 = a real difference; positive = champion earns more).

## E3: calibrators on test (fit on the cal days)

| calibrator | NE | ECE | Σp/Σy |
|---|---|---|---|
| none | 0.79011 | 0.00149 | 1.034 |
| temperature | 0.79011 | 0.00148 | 1.016 |
| platt | 0.78978 | 0.00105 | 0.998 |
| isotonic | 0.79076 | 0.00055 | 0.998 |

The champion's calibrator was chosen on the cal days BEFORE this table existed; this table is reported, not used for selection.
