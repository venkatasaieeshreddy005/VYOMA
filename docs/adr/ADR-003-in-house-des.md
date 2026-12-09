# ADR-003 In-house discrete-event engine instead of SimPy

**Status:** accepted

**Context.** SimPy was unavailable to test; the twin needs only a time-ordered event heap.

**Decision.** ~40-line heap scheduler plus domain logic, validated against hand-computed cases.

**Consequences.** Fully tested, no dependency. Fewer SimPy features (resources/interrupts); can be swapped later behind the same scenario API.
