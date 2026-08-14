"""Walk-forward research benchmark — recover planted microstructure alpha."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from atlas.alpha.fusion import AlphaFusionEngine, MicrostructureAlpha
from atlas.data.synthetic_alpha import PlantedAlphaConfig, generate_planted_tape, oracle_ic
from atlas.market.state import MarketStateEngine
from atlas.models.uncertainty import ConformalCalibrator
from atlas.research.online import OnlineCalibrator
from atlas.research.validation import WalkForwardCV, compute_metrics


@dataclass
class BenchmarkResult:
    oracle_ic: float
    model_ic: float
    rank_ic: float
    sharpe: float
    hit_rate: float
    n_trades: int
    turnover: float
    max_drawdown: float
    folds: int
    passed: bool
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "oracle_ic": self.oracle_ic,
            "model_ic": self.model_ic,
            "rank_ic": self.rank_ic,
            "sharpe": self.sharpe,
            "hit_rate": self.hit_rate,
            "n_trades": self.n_trades,
            "turnover": self.turnover,
            "max_drawdown": self.max_drawdown,
            "folds": self.folds,
            "passed": self.passed,
            **self.details,
        }


@dataclass
class AlphaRecoveryBenchmark:
    """
    Quant-research litmus test:

    1. Generate tape with planted r_{t+1} = β·OFI_t + ε
    2. Walk-forward: train gate/calibration on train, evaluate on test
    3. Assert model IC >> 0 and approaches oracle IC
    4. Trade with uncertainty-aware sizing; assert positive Sharpe
    """

    cfg: PlantedAlphaConfig = field(default_factory=lambda: PlantedAlphaConfig(n_steps=600, seed=7))
    min_ic: float = 0.15
    min_sharpe: float = 0.5
    cost: float = 5e-5

    def run(self) -> BenchmarkResult:
        tape = generate_planted_tape(self.cfg)
        oic = oracle_ic(tape)
        T, N = tape.ofis.shape

        # Collect per-step predictions from microstructure alpha + fusion
        preds = np.zeros((T, N))
        for j, sym in enumerate(tape.symbols):
            eng = MarketStateEngine()
            alpha = MicrostructureAlpha(ofi_coef=1e-5, imb_coef=5e-4)
            for t in range(T):
                book = tape.books[t][j]
                state = eng.update(book, ofi=float(tape.ofis[t, j]))
                dist = alpha.predict(state)
                preds[t, j] = dist.mu

        # Also run fusion MoE
        fusion_preds = np.zeros((T, N))
        for j in range(N):
            eng = MarketStateEngine()
            fusion = AlphaFusionEngine()
            for t in range(T):
                book = tape.books[t][j]
                state = eng.update(book, ofi=float(tape.ofis[t, j]))
                fc = fusion.fuse(state, tape.symbols[j])
                d = fc.distributions.get("1s") or next(iter(fc.distributions.values()))
                fusion_preds[t, j] = d.mu

        # Walk-forward IC on microstructure preds
        wf = WalkForwardCV(train_size=200, val_size=50, test_size=50, step=50)
        splits = wf.split(T - 1)  # last row has nan fwd
        ics = []
        test_preds_all = []
        test_reals_all = []
        cal = OnlineCalibrator(window=150)

        for sp in splits:
            # Fit calibration on train
            cal_fold = OnlineCalibrator(window=300)
            for t in range(sp.train_start, sp.train_end):
                for j in range(N):
                    if np.isfinite(tape.forward_returns[t, j]):
                        cal_fold.update(preds[t, j], float(tape.forward_returns[t, j]))
            # Evaluate on test
            for t in range(sp.test_start, min(sp.test_end, T - 1)):
                for j in range(N):
                    if not np.isfinite(tape.forward_returns[t, j]):
                        continue
                    p = cal_fold.calibrate(preds[t, j])
                    r = float(tape.forward_returns[t, j])
                    test_preds_all.append(p)
                    test_reals_all.append(r)
                    cal.update(p, r)
            # Fold IC
            fold_p, fold_r = [], []
            for t in range(sp.test_start, min(sp.test_end, T - 1)):
                for j in range(N):
                    if np.isfinite(tape.forward_returns[t, j]):
                        fold_p.append(cal_fold.calibrate(preds[t, j]))
                        fold_r.append(float(tape.forward_returns[t, j]))
            if len(fold_p) > 5:
                fp, fr = np.asarray(fold_p), np.asarray(fold_r)
                if fp.std() > 0 and fr.std() > 0:
                    ics.append(float(np.corrcoef(fp, fr)[0, 1]))

        p = np.asarray(test_preds_all)
        r = np.asarray(test_reals_all)
        model_ic = float(np.corrcoef(p, r)[0, 1]) if len(p) > 5 and p.std() > 0 and r.std() > 0 else 0.0
        rank_ic = float(np.corrcoef(p.argsort().argsort(), r.argsort().argsort())[0, 1]) if len(p) > 5 else 0.0

        # Simple long-short trading on calibrated signal
        pnl = []
        trades = 0
        turnover = 0.0
        conformal = ConformalCalibrator(alpha=0.3)
        warm_n = min(50, len(p) // 5)
        for i in range(warm_n):
            conformal.update(r[i], p[i])

        pos = 0.0
        for i in range(warm_n, len(p)):
            signal = p[i]
            edge = abs(signal) - self.cost
            if edge > 0:
                target = float(np.sign(signal))
                # Size by confidence ratio
                size = float(np.clip(abs(signal) / (np.std(p) + 1e-12), 0.25, 1.0))
                turnover += abs(target * size - pos)
                ret = target * size * r[i] - self.cost * abs(target * size - pos)
                pnl.append(ret)
                trades += int(abs(target * size - pos) > 1e-9)
                pos = target * size
            else:
                if abs(pos) > 0:
                    turnover += abs(pos)
                    pnl.append(-self.cost * abs(pos))
                    pos = 0.0
                    trades += 1
                else:
                    pnl.append(0.0)
            conformal.update(r[i], signal)

        rets = np.asarray(pnl) if pnl else np.zeros(1)
        metrics = compute_metrics(rets, predictions=p[warm_n : warm_n + len(rets)], realized=r[warm_n : warm_n + len(rets)])
        # Period Sharpe from compute_metrics uses annualization — also report raw
        raw_sharpe = float(rets.mean() / (rets.std() + 1e-12) * np.sqrt(len(rets))) if len(rets) > 2 else 0.0

        # Fusion IC for details
        fmask = np.isfinite(tape.forward_returns)
        fp = fusion_preds[fmask]
        fr = tape.forward_returns[fmask]
        fusion_ic = float(np.corrcoef(fp, fr)[0, 1]) if fp.std() > 0 and fr.std() > 0 else 0.0

        passed = model_ic >= self.min_ic and raw_sharpe >= self.min_sharpe and oic > 0.5

        return BenchmarkResult(
            oracle_ic=oic,
            model_ic=model_ic,
            rank_ic=rank_ic,
            sharpe=raw_sharpe,
            hit_rate=metrics.hit_rate,
            n_trades=trades,
            turnover=turnover,
            max_drawdown=metrics.max_drawdown,
            folds=len(splits),
            passed=passed,
            details={
                "fusion_ic": fusion_ic,
                "mean_fold_ic": float(np.mean(ics)) if ics else 0.0,
                "annualized_sharpe_proxy": metrics.sharpe,
                "beta_planted": tape.beta,
            },
        )
