# Functional grasping with `pure25` and `full26`

Each frozen policy must contact the grasp region and leave the functional region visible. Table III reports results for unseen subtypes in familiar functional categories. `XHand` achieved 91.25% success, `Shadow` 86.30% and `Wuji` 91.20%.

| Hand | Frozen Policy Module | Candidate Search Budget |
|---|---|---:|
| `XHand` | [`pure25/five_agent.py`](pure25/five_agent.py) | 232 |
| `Shadow` | [`pure25/six_agent.py`](pure25/six_agent.py) | 174 |
| `Wuji` | [`pure25/four_agent.py`](pure25/four_agent.py) | 108 |

[`pure25/agent.py`](pure25/agent.py) selects the frozen planner for each hand. [`pure25/full26/protocol.json`](pure25/full26/protocol.json) defines the evaluation and [`pure25/judge.py`](pure25/judge.py) scores it.

## Verify the files and run the judge self-test

The self-test checks the functional region and occlusion on CPU. It requires only `numpy`.

```bash
sha256sum --check --strict SHA256SUMS
python3 -I -B pure25/judge.py
```
