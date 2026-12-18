# custom_8 — Inventar als Negativ-Information

Was in einer Voliere nicht lebt, kann dort nicht rufen. Trotzdem gehören
51–72 % der ARIA-Detektionen (Konfidenz ≥ 0,3) in den dev-Volieren zu Arten,
die nicht im Inventar stehen (gemessen 2026-09-30). Einige Verwechslungen sind
offensichtlich:

| Voliere | Zielart | häufigste fehlende Art |
|---|---|---|
| dev_2 / dev_4 | Rosaflamingo | American Flamingo (3.705 / 9.115 Detektionen) |
| dev_1 / dev_3 | Blutschnabelweber (Quelea) | Village Weaver (5.187 / 4.538) |

custom_8 bereinigt die Detektionen vor der Merkmalsberechnung. Entweder werden
fehlende Arten gefiltert, oder ihre Konfidenz wird der verwechselten
vorhandenen Art zugeschlagen.

**Einzigartig:** Greift auf der Detektor-Ebene an, die alle Ansätze teilen.
Leons Whitelist (67 Arten) hob das Flamingo-Merkmal fCWR schon um etwa 40 %;
custom_8 macht daraus eine gemessene, artgenaue Zuordnung.

**Risiken:** Ein Teil der „fehlenden“ Arten sind Namensabweichungen oder
Wildvögel (Haussperling, Kuhreiher). Das Inventar je Eval-Voliere stammt aus
der nach der Challenge veröffentlichten Wahrheit. Legal im Sinne der Challenge
ist nur eine globale Artenliste (WP-C8-05).

Arbeitspakete: WP-C8-01–07.
