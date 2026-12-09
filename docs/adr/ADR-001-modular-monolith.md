# ADR-001 Modular monolith

**Status:** accepted

**Context.** One developer, one laptop, spec forbids microservices without measured need.

**Decision.** Single Python package with enforced dependency direction; FastAPI as a thin optional shell; services callable without HTTP.

**Consequences.** Simple to test and run; API can be split later because logic is outside the web layer. In-memory state is single-process.
