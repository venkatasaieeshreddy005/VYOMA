# ADR-007 Human approval is a separate authenticated step

**Status:** accepted

**Context.** Spec forbids unattended dispatch; the copilot must be safe.

**Decision.** No consequential tool exists; approvals are records decided by a different human (or admin) via their own endpoint; promotion needs explicit human_approved plus server-side gates.

**Consequences.** Slower workflow by design; auditable.
