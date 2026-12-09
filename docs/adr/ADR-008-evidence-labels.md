# ADR-008 Evidence labels on every what-if

**Status:** accepted

**Context.** Digital-twin deltas are easy to misread as causal proof.

**Decision.** Every result carries SIMULATION_ESTIMATE / OBSERVATIONAL_ASSOCIATION; CAUSAL_ESTIMATE is never produced without a design.

**Consequences.** Honest but conservative; DoWhy/EconML integration is future work.
