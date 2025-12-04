# ai-service/main.py
from datetime import datetime
from typing import List, Dict, Any

import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="EA Regime & Risk Analyzer", version="0.1.0")


# ---------- Pydantic Models ----------


class TradeInput(BaseModel):
    open_time: datetime
    close_time: datetime
    symbol: str
    direction: str
    lot: float
    open_price: float
    close_price: float
    pips: float
    profit: float


class EAAnalysisRequest(BaseModel):
    ea_name: str
    account_id: int
    symbol: str
    timeframe: str
    trades: List[TradeInput]


class SummaryMetrics(BaseModel):
    total_trades: int
    win_rate: float
    loss_rate: float
    expectancy: float
    profit_factor: float | None
    max_drawdown: float
    max_drawdown_pct: float | None


class EAAnalysisResponse(BaseModel):
    summaryMetrics: SummaryMetrics
    riskFlags: List[Dict[str, Any]]
    regimeStats: Dict[str, Any]
    anomalies: List[Dict[str, Any]]
    suggestions: List[Dict[str, Any]]


# ---------- Helper Functions ----------


def session_from_hour(hour: int) -> int:
    if 0 <= hour < 8:
        return 0  # Asia
    if 8 <= hour < 16:
        return 1  # London
    return 2  # New York


def build_equity_curve(profits: np.ndarray) -> np.ndarray:
    return profits.cumsum()


def max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = equity[0]
    max_dd = 0.0
    for v in equity:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > max_dd:
            max_dd = dd
    return float(max_dd)


def sequence_streaks(profits: np.ndarray):
    loss_streak, win_streak = [], []
    l_run = w_run = 0
    for p in profits:
        if p < 0:
            l_run += 1
            w_run = 0
        elif p > 0:
            w_run += 1
            l_run = 0
        else:
            l_run = w_run = 0
        loss_streak.append(l_run)
        win_streak.append(w_run)
    return np.array(loss_streak), np.array(win_streak)


def local_slope(equity: np.ndarray, idx: int, window: int = 5) -> float:
    n = equity.size
    start = max(0, idx - window)
    end = idx + 1
    y = equity[start:end]
    t = np.arange(start, end)
    if y.size < 2:
        return 0.0
    t_c = t - t.mean()
    a = float((t_c * (y - y.mean())).sum() / (t_c**2).sum())
    return a


def compute_basic_metrics(trades: List[TradeInput]) -> SummaryMetrics:
    n = len(trades)
    if n == 0:
        return SummaryMetrics(
            total_trades=0,
            win_rate=0.0,
            loss_rate=0.0,
            expectancy=0.0,
            profit_factor=None,
            max_drawdown=0.0,
            max_drawdown_pct=None,
        )

    profits = np.array([t.profit for t in trades], dtype=float)
    wins = profits > 0
    losses = profits < 0

    win_rate = float(wins.mean())
    loss_rate = float(losses.mean())
    avg_win = profits[wins].mean() if wins.any() else 0.0
    avg_loss = abs(profits[losses].mean()) if losses.any() else 0.0
    pf = None
    if wins.any() and losses.any() and avg_loss != 0:
        pf = (avg_win * wins.sum()) / (avg_loss * losses.sum())

    expectancy = float(profits.mean())

    eq = build_equity_curve(profits)
    dd = max_drawdown(eq)
    max_eq = float(eq.max()) if eq.size > 0 else 0.0
    dd_pct = (dd / max_eq * 100.0) if max_eq > 0 else None

    return SummaryMetrics(
        total_trades=n,
        win_rate=win_rate,
        loss_rate=loss_rate,
        expectancy=expectancy,
        profit_factor=pf,
        max_drawdown=dd,
        max_drawdown_pct=dd_pct,
    )


def build_features(trades: List[TradeInput]) -> Dict[str, Any]:
    if not trades:
        return {
            "X": np.empty((0, 0)),
            "feature_names": [],
            "profits": np.array([]),
            "equity": np.array([]),
        }

    trades_sorted = sorted(trades, key=lambda t: t.open_time)
    profits = np.array([t.profit for t in trades_sorted], dtype=float)
    pips = np.array([t.pips for t in trades_sorted], dtype=float)
    equity = build_equity_curve(profits)
    loss_streak, win_streak = sequence_streaks(profits)

    abs_pips = np.abs(pips)
    median_abs = float(np.median(abs_pips)) if abs_pips.size > 0 else 1.0
    if median_abs == 0:
        median_abs = 1.0
    vol_norm = abs_pips / median_abs

    rows = []
    for i, t in enumerate(trades_sorted):
        duration = max(1.0, (t.close_time - t.open_time).total_seconds() / 60.0)
        hour = t.open_time.hour
        sess = session_from_hour(hour)
        is_buy = 1.0 if t.direction.lower().startswith("buy") else 0.0
        slope = local_slope(equity, i, window=5)

        look_ahead = 5
        start = i
        end = min(equity.size, i + 1 + look_ahead)
        seg = equity[start:end]
        eq_now = equity[i]
        if seg.size > 0:
            run_up = float(np.max(seg) - eq_now)
            dd_local = float(eq_now - np.min(seg))
        else:
            run_up = 0.0
            dd_local = 0.0

        rows.append(
            [
                duration,  # 0
                hour,  # 1
                sess,  # 2
                is_buy,  # 3
                t.lot,  # 4
                abs_pips[i],  # 5
                vol_norm[i],  # 6
                slope,  # 7
                run_up,  # 8
                dd_local,  # 9
                loss_streak[i],  # 10
                win_streak[i],  # 11
            ]
        )

    feature_names = [
        "duration_minutes",
        "hour",
        "session",
        "is_buy",
        "lot",
        "abs_pips",
        "vol_norm",
        "equity_slope_local",
        "run_up_local",
        "drawdown_local",
        "loss_streak_len",
        "win_streak_len",
    ]

    X = np.asarray(rows, dtype=float)
    return {
        "X": X,
        "feature_names": feature_names,
        "profits": profits,
        "equity": equity,
        "vol_norm": vol_norm,
    }


def map_clusters_to_regimes(X: np.ndarray, profits: np.ndarray, labels: np.ndarray):
    n_clusters = int(labels.max()) + 1
    stats = {}
    for c in range(n_clusters):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            stats[c] = dict(mean_vol=0.0, mean_abs=0.0, mean_profit=0.0, mean_slope=0.0)
            continue
        abs_p = X[idx, 5]
        vol = X[idx, 6]
        slope = X[idx, 7]
        prof = profits[idx]
        stats[c] = dict(
            mean_vol=float(vol.mean()),
            mean_abs=float(abs_p.mean()),
            mean_profit=float(prof.mean()),
            mean_slope=float(slope.mean()),
        )

    news_c = max(
        stats.keys(),
        key=lambda c: stats[c]["mean_vol"] + stats[c]["mean_abs"],
    )
    stable_c = min(
        stats.keys(),
        key=lambda c: stats[c]["mean_vol"] + stats[c]["mean_abs"],
    )
    remaining = {c for c in stats.keys() if c not in [news_c, stable_c]}
    if remaining:
        trend_c = max(
            remaining,
            key=lambda c: stats[c]["mean_slope"] + max(0.0, stats[c]["mean_profit"]),
        )
        choppy_candidates = remaining - {trend_c}
        choppy_c = list(choppy_candidates)[0] if choppy_candidates else trend_c
    else:
        trend_c = stable_c
        choppy_c = news_c

    mapping = {}
    for c in stats.keys():
        if c == news_c:
            mapping[c] = "News-spike"
        elif c == stable_c:
            mapping[c] = "Stable"
        elif c == trend_c:
            mapping[c] = "Trend"
        elif c == choppy_c:
            mapping[c] = "Choppy"
        else:
            mapping[c] = "Unknown"
    return mapping, stats


def detect_anomalies(profits: np.ndarray, vol_norm: np.ndarray, equity: np.ndarray):
    anomalies = []
    if profits.size == 0:
        return anomalies

    mean_p = profits.mean()
    std_p = profits.std() if profits.std() > 0 else 1.0

    for i, p in enumerate(profits):
        if p < mean_p - 2.5 * std_p:
            anomalies.append(
                dict(
                    index=i,
                    type="large_loss",
                    message=f"Trade {i} has unusually large loss ({p:.2f}).",
                )
            )
        if vol_norm[i] > 3.0:
            anomalies.append(
                dict(
                    index=i,
                    type="high_volatility",
                    message=f"Trade {i} is in very high volatility (vol_norm={vol_norm[i]:.2f}).",
                )
            )

    for i in range(equity.size):
        look_ahead = 5
        start = i
        end = min(equity.size, i + 1 + look_ahead)
        eq_now = equity[i]
        local_min = float(np.min(equity[start:end]))
        dd_local = eq_now - local_min
        if dd_local > 0 and dd_local > abs(mean_p) * 10:
            anomalies.append(
                dict(
                    index=i,
                    type="local_drawdown",
                    message=f"Large local drawdown after trade {i} ({dd_local:.2f}).",
                )
            )

    return anomalies


def generate_suggestions(
    ea_name: str,
    symbol: str,
    timeframe: str,
    metrics: SummaryMetrics,
    regime_labels: List[str],
    profits: np.ndarray,
    anomalies: List[Dict[str, Any]],
):
    suggestions: List[Dict[str, Any]] = []

    # Regime-level stats
    regime_stats: Dict[str, Dict[str, Any]] = {}
    for i, r in enumerate(regime_labels):
        if r not in regime_stats:
            regime_stats[r] = {"count": 0, "profits": []}
        regime_stats[r]["count"] += 1
        regime_stats[r]["profits"].append(float(profits[i]))

    for regime, st in regime_stats.items():
        count = st["count"]
        mean_p = float(np.mean(st["profits"])) if st["profits"] else 0.0
        if count < 5:
            continue

        if regime == "Trend":
            if mean_p > 0:
                suggestions.append(
                    dict(
                        type="timing",
                        priority="high",
                        text=(
                            f"EA {ea_name} บน {symbol} TF {timeframe} ทำผลงานดีในตลาด Trend – "
                            "พิจารณาเปิด EA เต็มช่วง Regime 'Trend' และใช้ trailing stop ให้ตามแนวโน้ม."
                        ),
                    )
                )
            else:
                suggestions.append(
                    dict(
                        type="timing",
                        priority="medium",
                        text=(
                            "แม้จะเป็น Regime 'Trend' แต่ EA ยังไม่ทำกำไรเฉลี่ยบวก – "
                            "ลองทบทวน logic ตามเทรนด์หรือการตั้ง SL/TP."
                        ),
                    )
                )

        if regime == "Choppy" and mean_p <= 0:
            suggestions.append(
                dict(
                    type="timing",
                    priority="high",
                    text=(
                        "Regime 'Choppy' มีผลตอบแทนเฉลี่ยไม่ดี – แนะนำลด lot "
                        "หรือปิด EA ในช่วงตลาด Choppy เพื่อลด drawdown."
                    ),
                )
            )

        if regime == "Stable" and mean_p > 0:
            suggestions.append(
                dict(
                    type="risk",
                    priority="medium",
                    text=(
                        "ตลาดนิ่ง (Stable) ให้กำไรเฉลี่ยดี – EA เหมาะกับตลาดผันผวนต่ำ "
                        "พิจารณาเพิ่มขนาด position แบบค่อยเป็นค่อยไปภายใต้ risk ต่อไม้ที่เหมาะสม."
                    ),
                )
            )

        if regime == "News-spike" and mean_p < 0:
            suggestions.append(
                dict(
                    type="timing",
                    priority="high",
                    text=(
                        "ตลาด News-spike ทำให้ EA ขาดทุนเฉลี่ย – ควรกำหนดกฎปิด EA ก่อน/ระหว่างข่าวแรง "
                        "หรือจำกัด lot ให้ต่ำมากในช่วงที่ volatility พุ่ง."
                    ),
                )
            )

    # Anomaly-based
    large_loss_count = sum(1 for a in anomalies if a["type"] == "large_loss")
    high_vol_count = sum(1 for a in anomalies if a["type"] == "high_volatility")

    if large_loss_count >= 3:
        suggestions.append(
            dict(
                type="risk",
                priority="high",
                text=(
                    f"พบดีลขาดทุนรุนแรง {large_loss_count} ครั้ง – "
                    "ทบทวน position sizing, จุด SL และ risk-per-trade ให้สัมพันธ์กับ volatility."
                ),
            )
        )

    if high_vol_count >= 3:
        suggestions.append(
            dict(
                type="risk",
                priority="medium",
                text=(
                    f"มีการเทรดในช่วง volatility สูงมาก {high_vol_count} ครั้ง – "
                    "ควรกำหนด filter ปิด EA หรือปรับลด lot เมื่อ vol_norm เกิน threshold."
                ),
            )
        )

    # Global risk from metrics
    if metrics.max_drawdown_pct is not None and metrics.max_drawdown_pct > 20:
        suggestions.append(
            dict(
                type="risk",
                priority="high",
                text=(
                    f"Max drawdown สูงกว่า 20% ({metrics.max_drawdown_pct:.1f}%) – "
                    "แนะนำลด risk-per-trade, ตรวจสอบการกระจาย EA และทบทวนช่วงเวลาที่ขาดทุนหนัก."
                ),
            )
        )

    if not suggestions:
        suggestions.append(
            dict(
                type="info",
                priority="low",
                text=(
                    "ไม่พบสัญญาณเสี่ยงรุนแรงจากข้อมูลที่มี – EA สามารถใช้งานต่อได้ "
                    "แต่ควรติดตาม Regime และ anomaly อย่างสม่ำเสมอ."
                ),
            )
        )

    return suggestions, regime_stats


# ---------- FastAPI Endpoint ----------


@app.post("/analyze-ea", response_model=EAAnalysisResponse)
def analyze_ea(req: EAAnalysisRequest) -> EAAnalysisResponse:
    trades = req.trades
    metrics = compute_basic_metrics(trades)
    feat = build_features(trades)
    X = feat["X"]
    profits = feat["profits"]
    equity = feat["equity"]
    vol_norm = feat["vol_norm"]

    if X.shape[0] >= 20:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        cluster_to_regime, cluster_stats = map_clusters_to_regimes(X, profits, labels)
        regime_labels = [cluster_to_regime[int(c)] for c in labels]
    else:
        labels = np.zeros(X.shape[0], dtype=int)
        regime_labels = ["Unknown"] * X.shape[0]
        cluster_stats = {}

    anomalies = detect_anomalies(profits, vol_norm, equity)
    suggestions, regime_stats = generate_suggestions(
        req.ea_name,
        req.symbol,
        req.timeframe,
        metrics,
        regime_labels,
        profits,
        anomalies,
    )

    risk_flags = []
    if metrics.win_rate < 0.4 and metrics.expectancy <= 0:
        risk_flags.append(
            dict(
                type="edge",
                level="high",
                message="Win rate ต่ำกว่า 40% และ expectancy ≤ 0 – EA ยังไม่มี edge ชัดเจน.",
            )
        )

    return EAAnalysisResponse(
        summaryMetrics=metrics,
        riskFlags=risk_flags,
        regimeStats=regime_stats,
        anomalies=anomalies,
        suggestions=suggestions,
    )
