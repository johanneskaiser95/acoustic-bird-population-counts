# synthaug_mb · Bestandsfehler mit Rufen aus `multibudget` (WP-F-12)

Dieselbe Frage und dasselbe Rezept wie `../synthaug_new` (WP-G-10), nur stammen die Zwillinge aus `multibudget_s0_g1` statt `cfm_g2`. `run.py` biegt die Pfade von `synthaug_new` um, statt dessen Code zu kopieren. Arm A sind die Zähler von dort, derselbe Vergleich gepaart nach Seed. Der Generator wurde gewählt, weil er in WP-F-05 die besten Rufmaße hat; `gen_twins.py` erzeugt die Rufe getrennt, weil `data_gen` und `data_gen/archive` dieselben Modulnamen nutzen.

Große Dateien: `data/mix/synthaug_mb/`. Regel: `prereg.json`, vor dem ersten Training eingefroren.
