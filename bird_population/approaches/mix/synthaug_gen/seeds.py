#!/usr/bin/env python3
"""WP-F-14: WP-F-13 with the generators trained from seeds 1 and 2. run.py stays as WP-F-13 froze it.

    $PY seeds.py <generator> pools|build|train|infer ...    same arguments as run.py; twins with gen_twins.py
"""
import run as RUN

GEN_SEEDS = (1, 2)
NEW = tuple(g.replace("_s0_", f"_s{k}_") for k in GEN_SEEDS for g in RUN.GENERATORS)
RUN.GENERATORS = RUN.GENERATORS + NEW   # point() and seeds() look it up at call time; only s0 reuses WP-F-12

if __name__ == "__main__":
    RUN.main()
