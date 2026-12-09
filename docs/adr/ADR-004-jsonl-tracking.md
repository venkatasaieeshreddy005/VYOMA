# ADR-004 JSONL experiment log instead of MLflow

**Status:** accepted

**Context.** Spec: use MLflow only if it adds real value; avoid infrastructure.

**Decision.** Append-only JSONL with run id, params, metrics, tags, git commit; registry stores full reports and manifests.

**Consequences.** Zero services. No UI or artifact store; migrate to MLflow if multi-user tracking is needed.
