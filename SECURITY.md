# Security Policy — AlphaShield GRC

## 1. Security-by-Default Principles

AlphaShield GRC is an evidence-centred Information Security Management System (ISMS) audit decision-support platform. Security boundaries are enforced in depth across the API, database, worker, object storage, and LLM adapter layers:

1. **Multi-Tenant Database Isolation (PostgreSQL RLS)**:
   - Every tenant-owned table (`memberships`, `jobs`, `audit_events`) has `ENABLE ROW LEVEL SECURITY` and `FORCE ROW LEVEL SECURITY`.
   - Every tenant-scoped database transaction explicitly executes `SET LOCAL app.tenant_id = '<uuid>'` after verifying the caller's membership.
   - If `app.tenant_id` is unset, empty, or malformed, the helper function `app_current_tenant_id()` returns `NULL` and all policies fail closed (zero rows returned on `SELECT`, permission denied on `INSERT`/`UPDATE`/`DELETE`).
   - Runtime database connections use dedicated `alphashield_app` (API) and `alphashield_worker` (Worker) roles (`NOSUPERUSER`, `NOCREATEDB`, `NOCREATEROLE`, `NOREPLICATION`, `NOBYPASSRLS`) separate from the schema migration role (`alphashield_migrator`).
2. **Authentication & Development Mode Guardrails**:
   - The local development identity provider (`DEV_AUTH_ENABLED=true`) is strictly gated to `APP_ENV=local`.
   - Startup configuration validation raises a fatal `RuntimeError` if `DEV_AUTH_ENABLED=true` when `APP_ENV` is `azure-demo`, `vps-demo`, `enterprise`, `enterprise-self-hosted`, or any value other than `local`.
3. **Immutable Audit Trail**:
   - `audit_events` are append-only from the application perspective (`alphashield_app` and `alphashield_worker` have `SELECT, INSERT` privileges only; `UPDATE`, `DELETE`, and `TRUNCATE` are revoked).
   - Platform-scoped events require an explicit `scope='platform'` and `tenant_id IS NULL` check constraint; tenant scope is never inferred from `NULL` alone.
4. **Safe Background Worker & Queue**:
   - Jobs are stored in PostgreSQL and claimed per-tenant via `FOR UPDATE SKIP LOCKED` with a unique `lease_token` fencing token.
   - Only allowlisted `job_type` values (`noop`, `health_check` in Sprint A0) are accepted at the Pydantic schema layer, DB `CHECK` constraint layer, and worker registry layer. Arbitrary shell or code execution is prohibited.
5. **Untrusted Content & LLM Safety**:
   - All model outputs are candidate assessments validated against strict Pydantic schemas and deterministic rules. The LLM cannot set final compliance states, close findings, or alter audit history.
   - Local Ollama (`http://host.docker.internal:11434`) is never exposed on public network interfaces.
6. **ISO Copyright & Content Entitlement Gate**:
   - No unlicensed ISO/IEC standard full text, tables, chunks, or embeddings may be committed to the repository or ingested without an approved `StandardContentEntitlement` record.

## 2. Prohibited Content in Version Control

Never commit any of the following to this repository:
- `.env.local` or any `.env.*` file containing passwords, tokens, or private URLs (only `.env.example` with placeholders is permitted).
- Real customer policies, Statements of Applicability (SoA), audit evidence, or PII.
- Copyrighted ISO/IEC standard full text or derived chunks/embeddings.
- Private keys, TLS certificates, or cloud service principal credentials.

## 3. Reporting a Vulnerability

If you discover a security vulnerability, tenant isolation bypass, or secret exposure:
1. **Do not open a public GitHub issue** with exploit details.
2. Use GitHub Private Vulnerability Reporting on the repository security advisories tab or contact the platform maintainer directly.
3. Include reproduction steps, affected component (`api`, `worker`, `migrations`, `storage`, `llm`), and impact assessment.
4. Immediately rotate any exposed credentials and revoke affected sessions or tokens.

## 4. Threat Model Reference

See [`docs/security/threat-model.md`](docs/security/threat-model.md) for the Sprint A0 STRIDE threat model and control mapping.
