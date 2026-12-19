# IMC Dealer Bot — Inter IIT Tech Meet 15.0

Automated RFQ market-making and exchange arbitrage trading agent built for the **IMC Trading Problem Statement** at **Inter IIT Tech Meet 15.0** (**Team `9786` — IIT (ISM) Dhanbad**).

Across nine progressive rounds scaling from a 2-asset synthetic market to a **300-product universe (50 independent root assets + 250 recursive settlement-formula derivatives)** under hard per-interval and end-of-session risk limits, the system evolved from dynamic-programming gap books into a real-time **Expectation Propagation** signal engine paired with sparse impact separation, one-lot break-even ladder execution, and online quadratic ranking-point flow optimization.

---

## Final Championship Standings

Computed from the official Tech Meet final scoreboard in [`results/final_results.csv`](results/final_results.csv) and per-round standings in [`results/roundwise/`](results/roundwise/):

| Metric | Team `9786` Result | Notes |
|---|---:|---|
| **Overall Final Rank** | **Tied #4 / 23** | Final Score **`62.0 / 100.0`** · **`216.63` Inter-IIT Points** · `0.0%` penalty |
| **Live Trading Bot Rank** | **#8 / 23** | **`11,083.65`** points across Rounds 1–5 + best 3 of Rounds 6–9 (dropped R6) |
| **Evaluation Breakdown** | `17 + 18 + 24 + 3` | Live Points `17`, Mid Eval `18 / 20`, End Eval `24 / 30`, Presentation `3 / 10` |
| **Rounds 7–9 Customer Notional** | **#1 / 23** | **`$5.08B`** (`$5,077,004,837`) traded across final championship regime |
| **Rounds 7–9 Customer Orders** | **#2 / 23** | **`1,516,482`** customer RFQ fills across Rounds 7–9 (`2,555,685` total R1–R9, `#4/23`) |
| **Peak Single-Round Finish** | **#2 / 23** | Round 5 (`$2.41M` mean PnL); plus **#4** in Round 3 and **#5** in Round 9 |

---

## Problem Overview

Every session simulates a two-sided market over discrete intervals where competing bots act as both **client market makers** and **exchange traders**:

1. **Client RFQ Quoting (`quote`)**: Clients submit buy/sell Requests for Quotes (RFQs) with a private price limit and, in later rounds, a client-specific accuracy $x \in [0, 1]$ at predicting future fair-value direction. The best dealer quote inside the client's limit wins the trade.
2. **Exchange Trading & Hedging (`hedge`)**: Dealers trade directly on the exchange to capture statistical edge, hedge client inventory, and manage risk—paying exchange taker fees, order-book walk (slippage), and price impact.
3. **Price Updates & Risk Limits**: Exchange prices move on clock ticks and dealer trades; per-product and group position limits are checked at each interval boundary, followed by a short closing window with tighter limits before deterministic formula settlement.

---

## Round-by-Round Progression & Results

| Round | Core Strategy & Evolution | Rank | Mean PnL | Customer Notional | Customer Orders | Round Pts |
|:---:|---|---:|---:|---:|---:|---:|
| **1** | Dynamic programming over 2-asset spread `(B - 2A)` with online monotone win curves | **12 / 23** | `$5.61` | `$398.8K` | `652` | `81.60` |
| **2** | Multi-gap dynamic programming across `(C=2A, D=2B, E=C+D)` with exact joint fees | **11 / 23** | `$46.66` | `$2.81M` | `5,866` | `83.94` |
| **3** | Informed-client drift ledger (`200`-tick horizon) and Kaplan-Meier rival win-curve fit | **4 / 23** | `$584.37` | `$4.85M` | `6,035` | `1,107.38` |
| **4** | 10-interval lookahead planner with voluntary limit penalties, boundary flips, and routed flow bonuses | **7 / 23** | `$237.21K` | `$6.67M` | `139` | `928.17` |
| **5** | Stochastic group planner (`AR(1)` gap estimation) and 2-regime shadow-price flow optimizer | **2 / 23** | `$2.41M` | `$7.50B` | `371,916` | `1,077.35` |
| **6** | Accuracy-weighted client signals over 50 roots + 250 formulas, impact filtering, CPU lag guard | **23 / 23** *(dropped)* | `-$249.41K` | `$835.83M` | `654,595` | `0.00` |
| **7** | **Expectation Propagation (EP)** joint root forecast, coordinate-ascent sizing, PnL-gated flow planner | **7 / 23** | `$46.85K` | `$1.04B` | `480,132` | `2,821.36` |
| **8** | 6-block EP forecast, break-even ladder orders, host-speed switch, Bayesian event booking, closing solver | **8 / 23** | `$96.65K` | `$1.78B` | `541,036` | `2,277.88` |
| **9** | Full-covariance warm-started EP, sparse impact tracker, forced-exit pricing, bit-identical cache pass | **5 / 23** | `$77.42K` | `$2.26B` | `495,314` | `2,660.68` |

---

## Core Architecture (Final Round 9 Bot)

Every bot is a self-contained `Dealer` class in Python + NumPy with zero external file I/O:

- **Joint Signal Inference (Expectation Propagation):** Treats live client RFQs as noisy directional signals on the `50` independent root assets (`M001–M050`) over five 10-update blocks, warm-starting inference between calls (`~41%` fewer sweeps within `0.09 bp`) and propagating forecasts into the `250` derivative products (`M051–M300`) via settlement formulas.
- **Fair-Value Impact Filtering:** Separates true price ticks from rival trading impact, fits root moves under a sparse impact model, and strips estimated rival impact from screen prices to avoid chasing stale moves.
- **Target Portfolio & Ladder Execution:** Sizes target positions jointly across all `300` products net of fees, book walk, measured fill latency, voluntary exit cost (`1.794 × fee_rate`), and forced-exit penalties, sending fine-grained break-even limit orders (`1–4` lots).
- **Online Quoting & Flow Optimization:** Combines reservation value (fair value + risk + exit cost) with live screen-fitted win curves to pick quotes maximizing $P(\text{win}) \times (\text{edge} + \text{flow bonus})$, solving per-order and per-notional flow bonuses online against rivals' pace and gated by $P(\text{mean PnL} > 0)$.
- **Hard Risk & Closing Guards:** Tracks in-flight orders and standing quotes against per-product and group limits at every boundary, runs a heap-based closing solver before settlement, and verifies deterministic speed optimizations across `~135,000` test callbacks in lockstep under Python 3.12 / NumPy 2.3.5.

---

## Documentation & Reports

- **Mid-Term Report:** [`reports/9786_midterm_report.pdf`](reports/9786_midterm_report.pdf) *(18 / 20)*
- **End-Term Report:** [`reports/9786_endterm_report.pdf`](reports/9786_endterm_report.pdf) *(24 / 30)*
- **Final Presentation Deck:** [`reports/9786_presentation.pdf`](reports/9786_presentation.pdf)

---

## Repository Structure

```text
imc-dealer-bot/
├── README.md
├── reports/
│   ├── 9786_midterm_report.pdf      # Mid-term competition technical report
│   ├── 9786_endterm_report.pdf      # End-term comprehensive methodology report
│   └── 9786_presentation.pdf        # Final defense presentation slides
├── results/
│   ├── final_results.csv            # Official overall Inter IIT Tech Meet 15.0 standings
│   └── roundwise/
│       ├── round_1.csv              # Round 1 official scoring breakdown
│       ├── ...
│       └── round_9.csv              # Round 9 official scoring breakdown
└── bots/
    ├── round-1/
    │   ├── 9786_round1.py           # Standalone Dealer bot
    │   └── 9786_round1.md           # Round architecture & design notes
    ├── ...
    └── round-9/
        ├── 9786_round9.py
        └── 9786_round9.md
```
