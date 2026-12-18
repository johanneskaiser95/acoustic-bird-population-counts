# custom_4 — N-Mixture-Modell auf Wiederholungszählungen

Die Population ist innerhalb einer Voliere konstant, und jeder Clip ist eine
wiederholte Zählung derselben N Vögel. Die Statistische Ökologie schätzt daraus
N und die Nachweiswahrscheinlichkeit p **gemeinsam** (N-Mixture, Royle 2004),
ohne Kalibrierung auf dev:

    y_t | N ~ BetaBinomial(N, p_h(t), ρ)    mit Zero-Inflation für inaktive Phasen

Dabei ist y_t die Zählung im Clip t (CRNN-Rufe bzw. rufende Vögel), p_h die
Nachweiswahrscheinlichkeit je Tagesstunde und ρ die Überdispersion.

**Einzigartig:** Der einzige Ansatz mit einem expliziten Beobachtungsmodell.
Die dev-Volieren dienen nur als Test, und das Modell liefert
Konfidenzintervalle aus der Likelihood.

**Bekannte Sackgasse, die hier adressiert wird:** Der binomiale
Momentenschätzer N̂ = μ²/(μ − σ²) scheiterte, weil die Rufe geklumpt sind
(σ²/μ = 1,5–2,1). custom_4 modelliert Klumpung (β-Binomial), Tagesgang (p_h),
Inaktivität (Zero-Inflation) und zeitliche Abhängigkeit (Ausdünnung auf
unabhängige „Besuche“).

**Risiken:** N-Mixture ist bei geklumpten Daten schlecht identifizierbar
(Barker et al. 2018). Zudem sind Rufe keine Vögel, deshalb braucht es eine
Abbildung Rufe → Rufer (WP-C4-05).

Arbeitspakete: WP-C4-01–08.
