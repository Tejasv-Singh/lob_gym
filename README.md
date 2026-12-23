# LOB gym

[![tests](https://github.com/Tejasv-Singh/lob_gym/actions/workflows/ci.yml/badge.svg)](https://github.com/Tejasv-Singh/lob_gym/actions/workflows/ci.yml)

A reinforcement learning environment for trading inside a limit order book, and the story of
an agent that lost money for a reason you can work out on paper.

## The agent lost to a one-line rule

The first version trained a Soft Actor-Critic agent on 153,542 order book updates of 700.HK
(Tencent), from a market simulator. The rule it had to beat was one line: buy when there are
more bids than asks, sell when there are fewer.

| Policy (v1) | Score | Trades |
|---|--:|--:|
| Do nothing | **0** | 0 |
| Agent, 5,000 steps | −638 | 38 |
| Imbalance rule | −7.37 million | 65,939 |
| Agent, 100,000 steps | −8.24 million | 124,713 |

More training made it worse, and doing nothing beat everything. There were two reasons.

**1. Every trade cost more than it could earn.** The rule did predict the price: each share
it traded gained HK$0.031 over the next 50 updates. But buying at the ask or selling at the
bid cost HK$0.498 a share, 16 times as much. The agent gained HK$0.005 and paid HK$0.466.

**2. The scoring had a flaw.** v1 charged a small fee for holding a position, but it never
limited the position or showed it to the agent. The agent ended up as much as 3.8 million
shares deep, and that holding fee is 53 % of its loss (58 % for the rule).

`lob-gym v1` reproduces this table from the original weights and shows the split.

## The maths

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/cost_vs_move_dark.png">
  <img alt="Average price move by holding period, next to the cost of a round trip" src="results/figures/cost_vs_move_light.png">
</picture>

A round trip pays the full spread plus two sets of fees. For a Hong Kong stock, that is

```
spread 9.0 bps  +  2 × (stamp duty 10 + exchange, clearing and levies 1.27) bps  =  31.5 bps
```

If you guess the direction right a share `p` of the time, a trade earns `(2p − 1) × average move`
on average. To break even you need `p = (1 + cost / move) / 2`. Over 50 updates the price moves
1.2 bps on average, so you would have to be right **1,386 % of the time**. Even after 5,000
updates, the longest hold tested, the average move (21 bps) does not cover the cost.

## Version 2: same agent, three price tags

If costs are the reason, the same agent should do well when trading is free and stop trading
when it is not. So v2 fixes the environment, models spread and fees, and trains five agents
for each case. All results are on later data the agents never saw.

**700.HK, simulated.** Basis points of the largest allowed position, per episode of 2,000
updates, ± one standard error over 15 test episodes.

| Cost of trading | Policy | Net | Price moves | Spread | Fees | Trades |
|---|---|--:|--:|--:|--:|--:|
| Free | Imbalance rule | +11.5 ± 5.7 | +11.5 | 0 | 0 | 12.0 |
| | **SAC agent** | **+41.9 ± 7.3** | +41.9 | 0 | 0 | 80.5 |
| | Perfect foresight | +104.6 ± 13.9 | +104.6 | 0 | 0 | 20.3 |
| Spread | Imbalance rule | −62.8 ± 11.0 | +11.5 | −74.3 | 0 | 12.0 |
| | **SAC agent** | **−0.9 ± 0.3** | +0.3 | −1.2 | 0 | 0.8 |
| | Perfect foresight | +12.5 ± 2.6 | +25.9 | −13.4 | 0 | 2.7 |
| Spread + fees | Imbalance rule | −198.2 ± 33.6 | +11.5 | −74.3 | −135.3 | 12.0 |
| | **SAC agent** | **0** | 0 | 0 | 0 | 0 |
| | Perfect foresight | +0.4 ± 0.2 | +6.6 | −1.6 | −4.5 | 0.4 |

- **Free:** the agent earns more than three times what the rule does. It can learn.
- **Spread + fees:** all five agents stay out of the market. That is the right call, because
  a trader who already knows the future makes only 0.4 bps.

**Real order books.** The same test on [FI-2010](https://arxiv.org/abs/1705.03233): five
Helsinki stocks, ten days in June 2010, tested on the last three days (132 episodes of 1,000
snapshots).

| Cost of trading | Policy | Net | Price moves | Spread | Trades |
|---|---|--:|--:|--:|--:|
| Free | Imbalance rule | +38.8 ± 3.0 | +38.8 | 0 | 32.7 |
| | **SAC agent** | **+87.6 ± 4.8** | +87.6 | 0 | 55.2 |
| | Perfect foresight | +311.0 ± 13.7 | +311.0 | 0 | 37.6 |
| Spread | Imbalance rule | −243.5 ± 11.4 | +38.8 | −282.3 | 32.7 |
| | **SAC agent** | **−3.7 ± 1.2** | +0.9 | −4.5 | 2.9 |
| | Perfect foresight | +123.7 ± 6.8 | +201.7 | −78.1 | 8.4 |

Real prices move enough to pay for the spread, as perfect foresight shows. The signals in the
book do not predict enough of it: at their most confident they catch about 4 bps, against a
spread of 16.3. The agent cuts its trading by 95 % and still loses slightly to doing nothing.

### Did it learn to stay out, or never start?

An untrained agent makes almost no trades either, so staying out proves little on its own. The
fair test is an agent that already trades a lot. These learn with free trading first, and then
costs are switched on.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/switch_dark.png">
  <img alt="Trades per episode climb while trading is free and collapse once costs are switched on" src="results/figures/switch_light.png">
</picture>

| Market with costs, test data | Net at the switch | Net after retraining | Trades |
|---|--:|--:|--:|
| 700.HK, spread + fees | −911.9 ± 51.8 | −1.0 ± 0.6 | 80.5 → 0.2 |
| Helsinki, spread | −411.9 ± 12.6 | −7.5 ± 1.8 | 55.2 → 6.0 |

On 700.HK they all but stop. On Helsinki they cut their trading by 89 %, and still lose a little.
The line is the mean of five seeds on validation data, and the band runs from the lowest seed to
the highest. The reported agent is always the last one, never the best checkpoint.

## What changed from v1

| v1 | v2 |
|---|---|
| Reward read the price 50 rows ahead and was not a real profit | Reward is the change in account value, and positions are closed at the end |
| No fees | Spread, depth and the 2025 Hong Kong fee schedule |
| Unlimited position, hidden from the agent | Position limit, and the agent sees what it holds |
| Orders filled on the same snapshot the agent had just seen | Orders fill one row later |
| Order flow imbalance ignored price changes | Full formula from Cont, Kukanov and Stoikov (2014) |
| Trained and tested on the same data | Split by time: train, validation, test |
| Switched to made-up data if the download failed | Missing data is an error |

## Quick start

```bash
git clone https://github.com/Tejasv-Singh/lob_gym && cd lob_gym
pip install -e ".[train,dev]"     # leave out "train" to skip PyTorch

lob-gym watch                     # print the book as the rule trades it
lob-gym v1                        # re-score the first version (needs "train")
lob-gym fetch fi2010              # download the real order books, 56 MB
lob-gym report                    # recompute every v2 table and figure
lob-gym train pulse --workers 2   # retrain, about 40 minutes on two CPU cores
pytest
```

It is a standard Gymnasium environment, so any agent library can use it:

```python
from lob_gym import HKEX_2025, EnvConfig, LOBEnv
from lob_gym.datasets import load_pulse

data = load_pulse()
env = LOBEnv(data.book, EnvConfig(fees=HKEX_2025), data.splits["train"])

obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step([0.5])  # hold half the maximum, long
print(env.ledger)  # price moves, spread and fees, booked separately
print(env.render())
```

```
  ask     609.00      278  ███████████████████
  ask     608.50      283  ████████████████████
  ask     608.00      178  ████████████
  ask     607.50      140  ██████████
  --- mid 607.250  spread 8.2 bps  position +0  net +0.00
  bid     607.00      299  █████████████████████
  bid     606.50      118  ████████
  bid     606.00      346  ████████████████████████
  bid     605.50      262  ██████████████████
```

## How it works

- **Action:** one number, the position to hold, from −1 (fully short) to +1 (fully long).
  Changes smaller than 20 % of the maximum are ignored, so doing nothing is easy to choose.
- **Fills:** a market order one row after the decision. It walks down the book level by level
  and pays fees on the amount traded.
- **Observation:** 14 numbers. Three book imbalances, order flow and returns over three
  windows, spread, depth, volatility, the position held and the time left.
- **Reward:** change in account value over the step, in basis points.
- **Training:** half of the episodes are mirrored (bids swapped with asks), so an agent cannot
  score by learning that one day went up.

| Module | |
|---|---|
| [`book.py`](lob_gym/book.py) | order book container and fills |
| [`costs.py`](lob_gym/costs.py) | fee schedules |
| [`features.py`](lob_gym/features.py) | order book signals |
| [`env.py`](lob_gym/env.py) | the environment and its ledger |
| [`economics.py`](lob_gym/economics.py) | cost against price move, signal strength, perfect foresight |
| [`datasets.py`](lob_gym/datasets.py) | Pulse, FI-2010 and synthetic data |
| [`train.py`](lob_gym/train.py), [`report.py`](lob_gym/report.py) | training, tables and figures |
| [`v1.py`](lob_gym/v1.py) | the first version, re-scored |

## Tests

- **Fills:** worked by hand, and checked never to beat the best price on offer.
- **Profit:** the rewards, the ledger and the cash balance are three separate counts, and they
  have to agree.
- **Looking ahead:** every row after a cut-off is scrambled. All observations and rewards
  before it must stay identical. v1's reward fails this check.
- **Published numbers:** the 700.HK results and the v1 table are recomputed from the files in
  this repository on every push.

## Limits

- **Market orders only.** A patient trader could post limit orders and earn the spread instead
  of paying it. That needs a model of the queue, and it is the obvious next step.
- **The market does not react** to the agent's orders, because the book is a replay.
- **700.HK is one simulated day,** so 15 test episodes is a small sample. FI-2010 is real but
  old, and has no timestamps. The loader infers where each day starts.
- **Perfect foresight** covers full-size positions inside one short episode. Holding for hours
  could earn more.
- **Fees leave out broker commission,** so real costs are higher.

## Data and references

- 700.HK book: Simudyne Pulse market simulator. See [`data/`](data/README.md).
- FI-2010: Ntakaris, Magris, Kanniainen, Gabbouj and Iosifidis (2018), CC BY 4.0.
- Order flow imbalance: Cont, Kukanov and Stoikov (2014), *The Price Impact of Order Book Events*.
- Fees: [HKEX transaction costs](https://www.hkex.com.hk/Services/Rules-and-Forms-and-Fees/Fees/Securities-(Hong-Kong)/Trading/Transaction?sc_lang=en)
  and the [settlement fee change of June 2025](https://www.hkex.com.hk/News/Market-Communications/2025/250221news?sc_lang=en).
