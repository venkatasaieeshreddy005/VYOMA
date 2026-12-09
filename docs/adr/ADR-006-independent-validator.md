# ADR-006 Independent validator and explicit statuses

**Status:** accepted

**Context.** A heuristic solver can have bugs; claims of optimality must not be overstated.

**Decision.** Separate validator over output events; invalid plans are discarded; statuses PROVEN_OPTIMAL only from exact enumeration.

**Consequences.** Trust in plans comes from checks, not from the solver; small runtime cost per plan.
