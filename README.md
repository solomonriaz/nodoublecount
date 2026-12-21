# nodoublecount

[![tests](https://github.com/solomonriaz/nodoublecount/actions/workflows/tests.yml/badge.svg)](https://github.com/solomonriaz/nodoublecount/actions/workflows/tests.yml)

Twelve sensors follow a weather balloon and tell each other what they think. Soon everyone's estimate contains bits of everyone else's. If you combine two of them as if they were independent, the same measurement counts twice. In my test that gave errors of 8 to 17 m while the sensors claimed to be right within 0.2 m. The two honest rules in this project stayed at 0.6 to 1.1 m, and what they claimed was true.

```python
import numpy as np

from nodoublecount import Estimate, careful, naive

a = Estimate(np.array([0.0, 0.0]), np.diag([1.0, 9.0]))
b = Estimate(np.array([1.0, 1.0]), np.diag([9.0, 1.0]))
print(naive(a, b).cov.diagonal())  # [0.9 0.9], only true if a and b share nothing
print(careful(a, b).cov.diagonal())  # [1.8 1.8], true whatever they share
```

## Inspired by Anduril

The [Lattice documentation](https://developer.anduril.com/guides/entities/overview) describes a fusion engine that brings reports from different sources together into one picture. The hard part of that problem is easy to overlook: two reports can go back to the same measurement. I built this to understand what happens then, and what can be done about it.

This is an independent project. It is not affiliated with Anduril and uses nothing of theirs.

## Three ways to combine estimates

| Function | Rule | Honest when |
|---|---|---|
| `naive` | adds up all information | the estimates share nothing |
| `careful` | covariance intersection (Julier and Uhlmann, 1997): weights that add up to 1 | always |
| `middle` | inverse covariance intersection (Noack et al., 2017) | two estimates share something that both have taken in |

An estimate is a mean and a covariance. The covariance says how large the error may be, and in which direction. It is honest if the real error is not larger.

`careful` takes any number of estimates at once. Choosing the best weights is the same problem as designing an experiment, and there is an old and very short method for it: multiply each weight by how useful its estimate still is, and repeat.

The tests do not trust the formulas. They build 300 pairs of estimates that share information in random ways and check that the promised covariance is never too small. The naive rule breaks its promise in most of them.

## Results

From `results.json`, written by `python benchmark.py`. The sensors stand in a circle and hear only the ones next to them. Each one measures how far away the balloon is along a single direction, so nobody can find it alone. Mean of 10 runs with 60 steps.

| Rule | Talks per step | Real error | Claimed error | Truth inside the 95% region |
|---|---|---|---|---|
| central computer with all measurements | | 0.43 m | 0.43 m | 96% |
| naive | 1 | 7.8 m | 0.19 m | 0% |
| naive | 6 | 17.2 m | 0.004 m | 0% |
| careful | 1 | 1.05 m | 1.59 m | 99% |
| careful | 6 | 0.64 m | 1.24 m | 99% |
| middle | 1 | 0.96 m | 1.37 m | 99% |
| middle | 6 | **0.59 m** | 1.06 m | 99% |

Talking more makes the naive rule worse and surer of itself. The honest rules get better with it.

Honesty has a price. The careful sensors are up to twice as good as they say, because they have to be ready for the worst case.

## Run it

```
git clone https://github.com/solomonriaz/nodoublecount
cd nodoublecount
pip install -e ".[dev]"
pytest
python benchmark.py
```

## Limitations

- `middle` is proven for two estimates. I use it for three by taking them in turn. The sensors stayed honest in the benchmark, which is not a proof.
- Everything is linear. A real sensor that measures angles needs an extra step.
- The sensors know which report belongs to which balloon. With many balloons, that is a hard problem of its own.

## License

MIT, for the code in this repository.
