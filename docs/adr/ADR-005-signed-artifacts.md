# ADR-005 Signed manifests for pickle-based artifacts

**Status:** accepted

**Context.** scikit-learn models are pickled; loading untrusted pickles executes code.

**Decision.** Confine deserialisation to ModelRegistry.load behind HMAC-signed manifest + SHA-256 + type check; lint test forbids other loads; no remote model download.

**Consequences.** Blocks tampering/swapping. Does not make a maliciously trained-and-signed model safe; a safe-format export (e.g. skops/ONNX) is future work.
