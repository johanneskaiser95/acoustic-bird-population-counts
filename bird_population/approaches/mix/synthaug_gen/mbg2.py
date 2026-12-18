#!/usr/bin/env python3
"""WP-N-08: WP-F-13 with multibudget at guidance 2, generator seeds 0-2. run.py and seeds.py stay as frozen.

    $PY mbg2.py <generator> pools|build|train|infer ...    same arguments as run.py; twins with gen_twins.py
"""
import seeds  # noqa: F401  first, so seeds.NEW is built from the frozen list
import run as RUN

NEW = tuple(f"multibudget_s{k}_g2" for k in (0, 1, 2))
RUN.GENERATORS = RUN.GENERATORS + NEW   # none is multibudget_s0_g1, so each gets its own folder and all counter seeds

if __name__ == "__main__":
    RUN.main()
