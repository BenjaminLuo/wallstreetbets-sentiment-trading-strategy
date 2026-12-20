# WallStreetBets Sentiment Trading Strategy

Backtesting retail sentiment trading strategies on SPY using daily r/WallStreetBets comments and a 4-model NLP ensemble (VADER, keyword lexicon, weighted financial lexicon, and FinBERT).

Built for UofT `APS1053` (Case Studies of AI in Finance).

## Visual Results (Full Period)

| Pure Sentiment (S1) | Sentiment + Technical Analysis (S2) | Inverse Sentiment / Contrarian (S3) |
| :---: | :---: | :---: |
| ![Pure Sentiment](results/full/Strategy%201:%20Pure%20Sentiment-backtest.png) | ![Sentiment + TA](results/full/Strategy%202:%20Sentiment%20+%20Technical%20Analysis-backtest.png) | ![Inverse Sentiment](results/full/Strategy%203:%20Inverse%20Sentiment%20(Contrarian)-backtest.png) |

<details>
<summary>Baselines & Regime Backtest Charts (Full, Bull, Bear, Flat)</summary>

**Full Period Baselines**

| Buy & Hold | Dollar Cost Averaging | Technical Analysis |
| :---: | :---: | :---: |
| ![Full Buy & Hold](results/full/Baseline:%20Buy%20and%20Hold-backtest.png) | ![Full DCA](results/full/Baseline:%20Dollar%20Cost%20Averaging-backtest.png) | ![Full TA](results/full/Baseline:%20Technical%20Analysis%20(EMA,%20BB,%20RSI,%20VWAP)-backtest.png) |

**Bull Regime**

| Buy & Hold | Pure Sentiment | Sentiment + TA | Inverse Sentiment |
| :---: | :---: | :---: | :---: |
| ![Bull B&H](results/bull/Baseline:%20Buy%20and%20Hold-backtest.png) | ![Bull S1](results/bull/Strategy%201:%20Pure%20Sentiment-backtest.png) | ![Bull S2](results/bull/Strategy%202:%20Sentiment%20+%20Technical%20Analysis-backtest.png) | ![Bull S3](results/bull/Strategy%203:%20Inverse%20Sentiment%20(Contrarian)-backtest.png) |

**Bear Regime**

| Buy & Hold | Pure Sentiment | Sentiment + TA | Inverse Sentiment |
| :---: | :---: | :---: | :---: |
| ![Bear B&H](results/bear/Baseline:%20Buy%20and%20Hold-backtest.png) | ![Bear S1](results/bear/Strategy%201:%20Pure%20Sentiment-backtest.png) | ![Bear S2](results/bear/Strategy%202:%20Sentiment%20+%20Technical%20Analysis-backtest.png) | ![Bear S3](results/bear/Strategy%203:%20Inverse%20Sentiment%20(Contrarian)-backtest.png) |

**Flat / Sideways Regime**

| Buy & Hold | Pure Sentiment | Sentiment + TA | Inverse Sentiment |
| :---: | :---: | :---: | :---: |
| ![Flat B&H](results/flat/Baseline:%20Buy%20and%20Hold-backtest.png) | ![Flat S1](results/flat/Strategy%201:%20Pure%20Sentiment-backtest.png) | ![Flat S2](results/flat/Strategy%202:%20Sentiment%20+%20Technical%20Analysis-backtest.png) | ![Flat S3](results/flat/Strategy%203:%20Inverse%20Sentiment%20(Contrarian)-backtest.png) |

</details>

## Overview

This project tests whether crowd sentiment from r/WallStreetBets daily threads carries useful signal for short-term SPY trading. Comments are scraped via Reddit's PRAW API, cleaned and tagged for entities and tickers, scored with a 4-model sentiment ensemble, and aligned with intraday SPY OHLCV bars. Three sentiment strategies are then backtested in Backtrader against three standard baselines across bull, bear, flat, and full-period regimes.

## Strategies & Sentiment Ensemble

The ensemble averages four sentiment signals (`VADER`, a bullish/bearish keyword lexicon, a weighted WSB financial lexicon, and `ProsusAI/finbert`) and feeds into six Backtrader strategies:

| ID | Strategy | Rule |
| :--- | :--- | :--- |
| B1 | Buy & Hold | Buy once and hold for the full window |
| B2 | Dollar Cost Averaging | Invest 5% of available cash each trading day |
| B3 | Technical Analysis | EMA-5 and RSI-14 crossover signals |
| S1 | Pure Sentiment | Buy when FinBERT > 0.2, sell when < -0.2 |
| S2 | Sentiment + TA | Buy when price > EMA-20 and sentiment > 0.1 |
| S3 | Inverse Sentiment | Contrarian strategy: buy on panic, sell on euphoria |

## Architecture

```mermaid
flowchart LR
    A[Reddit PRAW API<br/>WSB Daily Threads] --> B[NLP Pipeline<br/>Cleaning + spaCy + 4-Model Ensemble]
    C[yfinance<br/>Intraday SPY OHLCV] --> D[Merged Dataset<br/>data/manual_merged_df.csv]
    B --> D
    D --> E[Backtrader Engine<br/>3 Baselines + 3 Sentiment Strategies]
    E --> F[Regime Charts<br/>results/full, bull, bear, flat]
```

## Tech Stack

- **NLP & ML:** Python, `transformers` (`ProsusAI/finbert`), `spacy`, `nltk`, `torch`
- **Data & Backtesting:** `backtrader`, `pandas`, `numpy`, `praw`, `yfinance`
- **Visualization:** `matplotlib`, `wordcloud`

## Getting Started

Processed datasets (`full_manual_spy.csv`, `manual_merged_df.csv`, `manual_spy_df.csv`) are already committed in `data/`, so you can run the full analysis without Reddit API credentials.

### Setup

```bash
git clone https://github.com/BenjaminLuo/wallstreetbets-sentiment-trading-strategy.git
cd wallstreetbets-sentiment-trading-strategy
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_lg
```

*(Optional)* If you want to re-scrape Reddit comments, copy `.env.example` to `.env` and add your Reddit script app `CLIENT_ID`, `CLIENT_SECRET`, and `DEV_NAME`.

### Run the Notebooks

- **`notebooks/02_main.ipynb`** (Main): Runs the full merge, sentiment analysis, and Backtrader regime evaluations.
- **`notebooks/01_data_collection.ipynb`** (Optional): Re-scrapes WSB comments via PRAW and fetches SPY bars via `yfinance`.
- **`notebooks/03_algo.ipynb`** (Experimental): Incomplete IBKR TWS live paper-trading prototype (requires TWS and `ibapi`).

## Project Structure

```text
.
├── src/             # NLP pipeline (processing.py) and Backtrader strategies (strategy.py)
├── notebooks/       # Data collection, main backtest pipeline, and IBKR sandbox
├── data/            # Pre-collected merged SPY and sentiment CSVs
├── results/         # Saved backtest charts for full, bull, bear, and flat regimes
├── docs/            # Midterm and Final Presentation PDFs
└── requirements.txt
```

## Presentations & Disclaimer

- [Final Presentation (PDF)](docs/Final%20Presentation.pdf)
- [Midterm Presentation (PDF)](docs/Midterm%20Presentation.pdf)

For educational and research purposes only. Nothing in this repository is financial advice.
