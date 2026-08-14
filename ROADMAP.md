# Roadmap

## ✅ Phase 0–3 + Complete Model (v0.3)

The platform implements the full causal trail:

```text
X → z → p(r|z) → Σ → w* → v* → venue → risk → fills → TCA → learn
```

### Complete model additions (v0.3)

- [x] 10-expert MoE alpha library
- [x] Multimodal foundation encoder (LOB + events + factors)
- [x] Conformal abstention
- [x] Online calibration (gain/bias, rolling IC)
- [x] Adaptive execution + POV + VWAP
- [x] Integrated AS market-making strategy
- [x] TCA decomposition
- [x] Multi-slice PnL attribution
- [x] Stress testing
- [x] `CompleteSystem` wiring object
- [x] JSON schemas for MarketEvent / AlphaForecast

### Remaining (real-world ops)

- [ ] Live TotalView-ITCH day files
- [ ] confluent-kafka / redis-py / psycopg adapters
- [ ] PyO3 bindings for `atlas_book`
- [ ] Broker UAT FIX
- [ ] Trained weights on real LOB (not synthetic)
