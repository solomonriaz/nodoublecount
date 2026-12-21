"""Four ways to combine estimates, for more and more talking. Writes results.json."""

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np

from nodoublecount import balloon, careful, in_turn, middle, naive, run

WAYS = {"central": None, "naive": naive, "careful": careful, "middle": in_turn(middle)}
SEEDS = 10


def one(job):
    way, talks, seed = job
    return run(balloon(), WAYS[way], talks=talks, seed=seed)


if __name__ == "__main__":
    table = []
    with ProcessPoolExecutor() as pool:
        for way, talks in product(WAYS, (1, 3, 6)):
            if way == "central" and talks > 1:
                continue
            found = np.mean(list(pool.map(one, [(way, talks, s) for s in range(SEEDS)])), axis=0)
            names = ("error", "claimed", "inside_95", "surprise")
            table.append(
                {
                    "way": way,
                    "talks": talks,
                    **{k: round(float(v), 3) for k, v in zip(names, found)},
                }
            )
            print(table[-1])
    with open("results.json", "w") as file:
        json.dump(table, file, indent=2)
