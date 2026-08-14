# ATLAS Complete Model

v0.3 wires the full causal trail into `atlas.system.CompleteSystem`:

```text
X_t → z_t → p(r|z) → Σ → w* → v* → venue → risk gate → fills → TCA → learn
```

## Complete stack

| Piece | Module |
|---|---|
| 10-expert MoE | order flow, MR, momentum, liquidity, stat-arb, XS, factor residual, vol, event, regime |
| Foundation model | LOB + event Transformer + factor MLP → μ,σ,Q,fill,adverse,vol,L,regime |
| Conformal abstention | `ConformalCalibrator` |
| Online calibration | gain/bias + rolling IC |
| Adaptive execution | AC + spread pause + urgency + POV/VWAP |
| Market making | regime-adaptive Avellaneda–Stoikov |
| TCA | IS = spread+impact+delay+opportunity+fees |
| Attribution | by symbol/strategy/venue/regime/hour/algo |
| Stress | SPY−8%, vol×2, liquidity crunch, sector shock |

```bash
atlas demo
# or
python -c "from atlas.system import CompleteSystem; print(CompleteSystem().run_synthetic(100))"
```
