# synthaug_gen · Woher kommt der Gewinn von Arm C? (WP-F-13)

WP-F-12 fand: Zähler nur aus erzeugten Rufen sind mit `multibudget` g 1 weit besser als mit `cfm_g2` (WP-G-10). Dort wechselten aber Generatorfassung, Guidance und Budget zugleich. Hier wird nur Arm C mit weiteren Generatoren wiederholt, damit sich das trennen lässt, und der Flamingo bekommt 10 Seeds wie Arm A.

`run.py` biegt die Pfade von `synthaug_new` um, wie `synthaug_mb`, aber je Generator. Arm A sind die Zähler aus WP-G-10. `multibudget_s0_g1` nutzt Zwillinge, Clips und Seeds 0–2 aus `synthaug_mb`. Große Dateien: `data/mix/synthaug_gen/<generator>/`. Die Vergleiche stehen in `prereg.json`, eingefroren vor dem ersten Training; sie wählen nichts aus.
