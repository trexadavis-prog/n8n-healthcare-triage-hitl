# `n8n-healthcare-triage-hitl` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify the unified two-workflow healthcare/accommodation triage & compliance escalation system live on n8n Cloud (`trexdavis.app.n8n.cloud`), ship a 100% locally portable Python FastAPI + Hybrid RAG + MCP + Podman Compose stack for post-trial \$0 operation, and tailor the Augusto Digital 2-page ATS resume + Indeed "To Apply" blurb.

**Architecture:** On n8n Cloud, two connected workflows in the `Healthcare Triage HITL` folder use n8n Gateway LLM credits, built-in Data Tables (guidelines, runbooks, audit logs), Wait-for-Approval HITL forms, and Execute Sub-workflow escalation. Locally, a Python FastAPI service provides deterministic synthetic PHI redaction, Hybrid BM25+token RAG with citations, Ollama (`qwen2.5-coder:3b`) structured classification, SHA-256 hash-chained SQLite audit logging, and a read-only MCP query server, packaged with self-hosted `workflows/local/*.json` and `compose.yaml` for Podman/Docker.

**Tech Stack:** n8n Cloud (MCP Workflow SDK, Data Tables, Gateway LLM credits), Python 3.11+, FastAPI, Pydantic v2, SQLite3, pytest, httpx, Ollama (`qwen2.5-coder:3b`), Podman / Docker Compose.

**Spec:** [2026-12-15-n8n-healthcare-triage-hitl-design.md](file:///home/tlad/.gemini/antigravity/scratch/n8n-healthcare-triage-hitl/docs/superpowers/specs/2026-12-15-n8n-healthcare-triage-hitl-design.md)

## Global Constraints

- **Repo root:** `/home/tlad/.gemini/antigravity/scratch/n8n-healthcare-triage-hitl`
- **Synthetic data only:** Zero real patient data or real PHI anywhere in code, fixtures, Data Tables, or docs.
- **n8n Cloud target:** `https://trexdavis.app.n8n.cloud`, personal project `Ngk0Z2UbxeIQ3X2Z`, folder `Healthcare Triage HITL`.
- **n8n skills protocol:** Invoke matching `n8n-*-official` skills before every n8n action; validate (`validate_workflow`), verify connections (`get_workflow_details`), and test (`test_workflow`) before `publish_workflow`; pass `skillsUsed` on every create/update.
- **Post-trial local portability:** `workflows/local/*.json` must have zero Cloud-only dependencies (no Gateway credentials, no Cloud-only IDs) and run via `podman-compose up` against host Ollama (`qwen2.5-coder:3b` on `host.containers.internal:11434`).

## Review Focus

1. **Multi-pattern PHI + non-PHI preservation:** A note containing SSN, DOB, phone, email, and MRN alongside a `CASE-2026-001` ID and `[ADA-401]` citation must redact all five PHI patterns while leaving the case ID and citation untouched (pinned in Task 2).
2. **Empty or off-topic RAG query:** An empty or unrelated query must return an empty/low-score result with `rag_confidence < 0.6` and never raise `ZeroDivisionError` (pinned in Task 3).
3. **Audit chain tamper detection:** Modifying a stored SQLite row directly must cause `verify_chain()` to return `False` (pinned in Task 4).
4. **Ollama timeout / malformed JSON fallback:** If Ollama is unreachable or returns non-JSON text, `/triage/classify` must fall back deterministically to a valid structured triage response with `riskLevel: "Yellow"` instead of 500-ing (pinned in Task 5).
5. **Invalid webhook payload:** Missing `caseId` or `rawNotes` on Workflow 1's webhook must return HTTP `400` JSON error via `Respond to Webhook` without writing an audit row or triggering Workflow 2 (pinned in Task 6).

---

### Task 1: Project Scaffold, Synthetic Knowledge Base & Fixtures

**Files:**
- Create: `requirements.txt`, `.env.example`, `.gitignore`
- Create: `data/eligibility_guidelines.json`
- Create: `data/compliance_runbooks.json`
- Create: `data/fixtures/case_green_routine.json`, `data/fixtures/case_yellow_missing_docs.json`, `data/fixtures/case_red_phi_urgent.json`

**Interfaces:**
- Produces: JSON corpora with records `{ "section_id": str, "title": str, "category": str, "keywords": list[str], "content": str }` and 3 synthetic webhook fixtures matching Workflow 1's input schema.

- [ ] **Step 1: Initialize git repo and create `requirements.txt`, `.env.example`, `.gitignore`**
  Dependencies: `fastapi`, `uvicorn[standard]`, `pydantic>=2.0`, `httpx`, `pytest`, `mcp` (optional/lightweight JSON-RPC fallback if unavailable). `.env.example` sets `OLLAMA_BASE_URL=http://host.containers.internal:11434`, `OLLAMA_MODEL=qwen2.5-coder:3b`, `AUDIT_DB_PATH=./data/audit.db`.
- [ ] **Step 2: Create `data/eligibility_guidelines.json` (6 public CMS/ADA guideline chunks)**
  Include section IDs `[ADA-101]` (Reasonable Accommodation Documentation), `[ADA-204]` (Extended Scheduling & Testing Windows), `[CMS-302]` (Non-Emergency Medical Transportation), `[CMS-310]` (Expedited Clinical Referral Criteria), `[CMS-405]` (Incomplete Referral Hold & Missing Docs Request), `[ADA-501]` (Interactive Process & Interim Support).
- [ ] **Step 3: Create `data/compliance_runbooks.json` (4 public HIPAA/safeguarding runbook chunks)**
  Include section IDs `[HIPAA-IR-01]` (Unredacted PHI Intake Containment), `[SAFEGUARD-02]` (Urgent Clinical Safety Escalation), `[AI-GOV-03]` (Low-Confidence RAG Mandatory Human Verification), `[AUDIT-04]` (Immutable Compliance Sign-Off & Retention).
- [ ] **Step 4: Create the 3 synthetic test fixtures in `data/fixtures/`**
  - `case_green_routine.json` (`CASE-2026-001`, clean accommodation request with referral attached)
  - `case_yellow_missing_docs.json` (`CASE-2026-002`, vague request, no docs attached, triggers low RAG confidence + Missing Docs)
  - `case_red_phi_urgent.json` (`CASE-2026-003`, synthetic SSN/DOB/phone + urgent clinical symptom flag, triggers PHI redaction + SEV-1 escalation)
- [ ] **Step 5: Verify JSON validity and install Python deps in local `.venv`**
  Run: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python -c "import json, glob; [json.load(open(f)) for f in glob.glob('data/**/*.json', recursive=True)]; print('OK')"`
  Expected: `OK`
- [ ] **Step 6: Commit**
  `git add . && git commit -m "chore: scaffold project, synthetic guidelines, runbooks, and fixtures"`

---

### Task 2: Synthetic PHI Redactor (`app/redactor.py`)

**Files:**
- Create: `app/__init__.py`, `app/redactor.py`
- Test: `tests/test_redactor.py`

**Interfaces:**
- Produces: `RedactionResult(BaseModel)` with fields `redacted_text: str`, `phi_leak_detected: bool`, `redacted_fields: list[str]`, `redaction_count: int`; function `redact_phi(text: str) -> RedactionResult`.

- [ ] **Step 1: Write failing tests in `tests/test_redactor.py`**
  - `test_redacts_all_phi_patterns_and_preserves_case_ids`: asserts SSN (`123-45-6789` -> `[REDACTED_SSN]`), DOB (`04/12/1988` -> `[REDACTED_DOB]`), phone (`(555) 234-5678` -> `[REDACTED_PHONE]`), email (`jane.doe@example.org` -> `[REDACTED_EMAIL]`), MRN (`MRN-998877` -> `[REDACTED_MRN]`) are redacted, `phi_leak_detected is True`, `redaction_count == 5`, while `CASE-2026-001` and `[ADA-101]` remain intact.
  - `test_clean_text_has_no_phi_flag`: clean synthetic note returns `phi_leak_detected is False` and `redaction_count == 0`.
- [ ] **Step 2: Run pytest to verify failure**
  Run: `.venv/bin/pytest tests/test_redactor.py -v`
  Expected: FAIL (`ModuleNotFoundError`)
- [ ] **Step 3: Implement `redact_phi(text: str) -> RedactionResult` in `app/redactor.py`**
  Use ordered compiled regexes for SSN, MRN, DOB (contextual `DOB`/`born` or MM/DD/YYYY), email, and US phone numbers.
- [ ] **Step 4: Run pytest to verify pass**
  Run: `.venv/bin/pytest tests/test_redactor.py -v`
  Expected: 2 passed
- [ ] **Step 5: Commit**
  `git add app/__init__.py app/redactor.py tests/test_redactor.py && git commit -m "feat: add deterministic synthetic PHI redactor"`

---

### Task 3: Hybrid BM25 + Token-Overlap RAG Retriever (`app/rag.py`)

**Files:**
- Create: `app/rag.py`
- Test: `tests/test_rag.py`

**Interfaces:**
- Consumes: `data/eligibility_guidelines.json`, `data/compliance_runbooks.json`.
- Produces: `CitationChunk(BaseModel)` (`section_id`, `title`, `category`, `content`, `score`), `RetrievalResult(BaseModel)` (`citations: list[CitationChunk]`, `rag_confidence: float`, `formatted_context: str`), `HybridRetriever(corpus_path: Path)` with `.retrieve(query: str, top_k: int = 3) -> RetrievalResult`.

- [ ] **Step 1: Write failing tests in `tests/test_rag.py`**
  - `test_retrieves_ada_accommodation_citations`: query `"mobility transport and extended appointment scheduling"` returns `[CMS-302]` and `[ADA-204]` in top 3 with `rag_confidence >= 0.6`.
  - `test_retrieves_hipaa_runbook_citations`: query `"unredacted SSN PHI leak containment"` against `compliance_runbooks.json` returns `[HIPAA-IR-01]` as top citation.
  - `test_empty_and_nonsense_query_returns_low_confidence`: `""` and `"zxqjvplm"` return `rag_confidence < 0.6` without raising.
- [ ] **Step 2: Run pytest to verify failure**
  Run: `.venv/bin/pytest tests/test_rag.py -v`
  Expected: FAIL
- [ ] **Step 3: Implement `HybridRetriever` in `app/rag.py`**
  Combine BM25 (k1=1.5, b=0.75) over tokenized title+content+keywords with exact keyword-overlap boost; normalize `rag_confidence` into `[0.0, 1.0]`.
- [ ] **Step 4: Run pytest to verify pass**
  Run: `.venv/bin/pytest tests/test_rag.py -v`
  Expected: 3 passed
- [ ] **Step 5: Commit**
  `git add app/rag.py tests/test_rag.py && git commit -m "feat: add hybrid BM25+keyword RAG retriever with citations"`

---

### Task 4: Append-Only Hash-Chained SQLite Audit Log (`app/audit.py`)

**Files:**
- Create: `app/audit.py`
- Test: `tests/test_audit.py`

**Interfaces:**
- Produces: `AuditRecordIn(BaseModel)` (`case_id`, `record_type`: `"triage" | "compliance"`, `triage_tier`, `risk_level`, `phi_leak_detected`, `rag_confidence`, `citations: list[str]`, `escalated`, `compliance_decision`, `hitl_decision`, `reviewer_name`, `reviewer_notes`), `AuditStore(db_path: Path)` with `append(record: AuditRecordIn) -> dict`, `list_records(limit: int = 50) -> list[dict]`, `get_case(case_id: str) -> list[dict]`, `compliance_summary() -> dict`, `verify_chain() -> bool`.

- [ ] **Step 1: Write failing tests in `tests/test_audit.py`**
  - `test_append_and_verify_hash_chain`: appending two records links `record[1]["prev_hash"] == record[0]["record_hash"]` and `verify_chain() is True`.
  - `test_tamper_detection_fails_verify_chain`: direct SQL `UPDATE` on `reviewer_notes` causes `verify_chain() is False`.
  - `test_get_case_and_compliance_summary`: filters by `case_id` and counts total/escalated/red-risk records.
- [ ] **Step 2: Run pytest to verify failure**
  Run: `.venv/bin/pytest tests/test_audit.py -v`
  Expected: FAIL
- [ ] **Step 3: Implement `AuditStore` in `app/audit.py`**
  SQLite table `audit_log` with canonical JSON SHA-256 hashing (`prev_hash` starting at `"GENESIS"`).
- [ ] **Step 4: Run pytest to verify pass**
  Run: `.venv/bin/pytest tests/test_audit.py -v`
  Expected: 3 passed
- [ ] **Step 5: Commit**
  `git add app/audit.py tests/test_audit.py && git commit -m "feat: add SHA-256 hash-chained SQLite audit store"`

---

### Task 5: Local Ollama Classifier, FastAPI Endpoints & MCP Server (`app/llm.py`, `app/main.py`, `app/mcp_server.py`)

**Files:**
- Create: `app/llm.py`, `app/main.py`, `app/mcp_server.py`
- Test: `tests/test_api_and_mcp.py`

**Interfaces:**
- Consumes: `redact_phi`, `HybridRetriever`, `AuditStore`.
- Produces:
  - `classify_intake(redacted_notes: str, requested_accommodation: str, documents_attached: list[str], rag_result: RetrievalResult, phi_leak_detected: bool) -> TriageClassification`
  - FastAPI `app` with endpoints: `GET /health`, `POST /redact`, `POST /rag/eligibility`, `POST /rag/runbook`, `POST /triage/classify`, `POST /audit`, `GET /audit`, `GET /audit/{case_id}`, `GET /audit/summary/compliance`
  - MCP tool functions in `app/mcp_server.py`: `list_audit_records(limit: int = 20)`, `get_case_audit(case_id: str)`, `get_compliance_summary()`, runnable over stdio.

- [ ] **Step 1: Write failing tests in `tests/test_api_and_mcp.py`**
  - `test_health_and_redact_and_rag_endpoints`: FastAPI `TestClient` checks `/health`, `/redact`, `/rag/eligibility`, `/rag/runbook`.
  - `test_classify_fallback_when_ollama_unreachable`: points `OLLAMA_BASE_URL` at an unreachable port, asserts `POST /triage/classify` returns `200` with valid schema (`triageTier`, `riskLevel`, `citedSummary`) and never 500s.
  - `test_audit_post_get_and_mcp_tools`: posts a triage record via `/audit`, reads it via `/audit/{case_id}`, and asserts `list_audit_records`, `get_case_audit`, `get_compliance_summary` return matching data.
- [ ] **Step 2: Run pytest to verify failure**
  Run: `.venv/bin/pytest tests/test_api_and_mcp.py -v`
  Expected: FAIL
- [ ] **Step 3: Implement `app/llm.py`, `app/main.py`, and `app/mcp_server.py`**
  `app/llm.py` calls Ollama `/api/chat` with `format: "json"` and `qwen2.5-coder:3b`, validating into `TriageClassification` with a deterministic rule-based fallback on timeout/connection/parse error. `app/mcp_server.py` exposes the 3 read-only audit tools via `mcp.server.fastmcp.FastMCP` (with a clean CLI/stdio entrypoint).
- [ ] **Step 4: Run full pytest suite**
  Run: `.venv/bin/pytest -v`
  Expected: All tests pass.
- [ ] **Step 5: Commit**
  `git add app/llm.py app/main.py app/mcp_server.py tests/test_api_and_mcp.py && git commit -m "feat: add FastAPI triage service, Ollama classifier, and MCP audit server"`

---

### Task 6: Build, Validate, Test & Publish Two Connected Workflows on n8n Cloud

**Files / Remote Resources:**
- n8n Cloud folder: `Healthcare Triage HITL` (project `Ngk0Z2UbxeIQ3X2Z`)
- n8n Data Tables: `eligibility_guidelines`, `compliance_runbooks`, `triage_audit_log`, `compliance_audit_log`
- n8n Workflow 2 (Sub-workflow): `Escalate compliance guardrail incident` (tags: `subworkflow`, `healthcare`, `compliance`)
- n8n Workflow 1 (Main): `Triage clinical accommodation intake` (tags: `healthcare`, `hitl`, `triage`)

**Interfaces:**
- Workflow 1 calls Workflow 2 via `Execute Workflow` passing `{ caseId, riskLevel, phiLeakDetected, urgentClinicalFlag, ragConfidence, redactedSummary, redactedFields }`.
- Workflow 2 returns `{ incidentId, severity, policyViolated, runbookCitations, complianceDecision, complianceReviewer }`.

- [ ] **Step 1: Load required n8n skills & SDK reference**
  Read `n8n-subworkflows-official`, `n8n-data-tables-official`, `n8n-node-configuration-official`, `n8n-expressions-official`, `n8n-ai-nodes-official`, `n8n-error-handling-official`, `n8n-code-nodes-official`, and call `get_workflow_sdk_reference` + `get_node_types` for exact parameter definitions.
- [ ] **Step 2: Create `Healthcare Triage HITL` folder and create + seed the 4 Data Tables**
  Create `eligibility_guidelines` and `compliance_runbooks` and seed rows from `data/eligibility_guidelines.json` and `data/compliance_runbooks.json`. Create `triage_audit_log` and `compliance_audit_log` with flat primitive columns (per `n8n-data-tables-official`).
- [ ] **Step 3: Build, validate, verify, and publish Workflow 2 (`Escalate compliance guardrail incident`)**
  - Explicit `Define Below` Execute Workflow Trigger.
  - Read `compliance_runbooks` Data Table -> score & attach citations -> Gateway LLM Severity Gate (structured output) -> Compliance HITL Wait Form (`Cleared to Proceed` / `Hold for Redaction Audit` / `Escalate to Clinical Director`) -> Insert into `compliance_audit_log` -> return structured result.
  - Run `validate_workflow`, `create_workflow_from_code` (with `folderId`, `description`, `skillsUsed`), `get_workflow_details` to verify all connections, `test_workflow` with pinned data, and `publish_workflow`.
- [ ] **Step 4: Build, validate, verify, test, and publish Workflow 1 (`Triage clinical accommodation intake`)**
  - Webhook (`POST /intake-triage`, `responseMode: 'responseNode'`).
  - Input validation (`If` missing `caseId` or `rawNotes` -> `400` Respond to Webhook).
  - Synthetic PHI Redaction -> Retrieve & score `eligibility_guidelines` Data Table -> Gateway LLM Classification & Cited Summary -> Risk Gate (`If` Yellow/Red/PHI/Urgent/Low-RAG -> Execute Workflow 2) -> Respond `202 Accepted` with `resumeUrl` -> HITL Wait Form (`Approve` / `Edit` / `Request Missing Docs`) -> Insert into `triage_audit_log`.
  - Error branches (`onError: 'continueErrorOutput'`) wired to `500` error response.
  - Run `validate_workflow`, `create_workflow_from_code`, `get_workflow_details`, `test_workflow` across invalid payload (`400`), Green, Yellow, and Red cases, and `publish_workflow`.

---

### Task 7: Post-Trial Local Portability (`workflows/`, `Dockerfile`, `compose.yaml`, `README.md`)

**Files:**
- Create: `workflows/cloud/triage-clinical-accommodation-intake.json`
- Create: `workflows/cloud/escalate-compliance-guardrail-incident.json`
- Create: `workflows/local/triage-clinical-accommodation-intake.local.json`
- Create: `workflows/local/escalate-compliance-guardrail-incident.local.json`
- Create: `Dockerfile`, `compose.yaml`, `README.md`

- [ ] **Step 1: Export exact Cloud workflows to `workflows/cloud/`**
  Fetch via `get_workflow_details` and write clean formatted JSON files.
- [ ] **Step 2: Generate self-hosted local-portable workflows in `workflows/local/`**
  Wire HTTP Request nodes to `http://fastapi:8000/redact`, `/rag/eligibility`, `/triage/classify`, `/rag/runbook`, `/audit` with zero Gateway or Cloud Data Table dependencies, preserving identical HITL Wait Form and Execute Sub-workflow architecture.
- [ ] **Step 3: Create `Dockerfile` and `compose.yaml`**
  Services: `fastapi` (builds `.`, exposes `8000`, `extra_hosts: ["host.containers.internal:host-gateway"]`) and `n8n` (`docker.n8n.io/n8nio/n8n:latest`, port `5678`, volume `n8n_data`, depends on `fastapi`).
- [ ] **Step 4: Validate Compose config and smoke-test FastAPI against live local Ollama**
  Run: `podman-compose config -q && echo COMPOSE_OK` and verify FastAPI `/triage/classify` works against `http://localhost:11434` (`qwen2.5-coder:3b`).
- [ ] **Step 5: Write `README.md`**
  Include Mermaid architecture diagram, Cloud vs Local comparison, 14-day post-trial local migration instructions (`podman-compose up`, importing `workflows/local/*.json`), MCP usage, and synthetic data disclaimer.
- [ ] **Step 6: Commit**
  `git add workflows/ Dockerfile compose.yaml README.md && git commit -m "feat: add Cloud exports, local self-hosted n8n workflows, Podman Compose, and README"`

---

### Task 8: Hands-On n8n Walkthrough & Augusto Digital Resume + Indeed Blurb

**Files:**
- Modify: `/home/tlad/.gemini/antigravity/scratch/trex-davis-resume/Trex_Davis_Resume_and_Portfolio.md`
- Verify: `/home/tlad/.gemini/antigravity/scratch/trex-davis-resume/build_pdf.py` (inspect `sync_markdown_sources()` first so edits aren't overwritten)
- Create: `/home/tlad/.gemini/antigravity/scratch/trex-davis-resume/augusto_digital_indeed_to_apply.md`

- [ ] **Step 1: Read current resume and AHW reference files**
  Read `Trex_Davis_Resume_and_Portfolio.md`, `build_pdf.py`, and key AHW references (`CurrDevAgents/CONTEXT.md`, `WorkFlowDoc/README.md`, `Notion-to-LMS/curriculum_system_flow_and_process.md`).
- [ ] **Step 2: Tailor `Trex_Davis_Resume_and_Portfolio.md` for Augusto Digital**
  - Add `n8n-healthcare-triage-hitl` project with real verified metrics/architecture.
  - Mirror Augusto's 3 "To Apply" pillars on Page 2 (n8n automations, prompt-based tools/agents, AI-enhanced apps/workflows), highlighting AHW HITL review/approval gates.
  - Include `n8n.io`, `Loveable.dev`, `RAG`, `MCP`, `Python`, `FastAPI`, `Docker/Podman` honestly in Technical Skills.
- [ ] **Step 3: Compile 2-page ATS PDF and visually verify page count & layout**
  Inspect `build_pdf.py`, run compilation, convert PDF pages to PNGs in scratch, and inspect via `read_file` to confirm clean 2-page ATS layout with zero overflow.
- [ ] **Step 4: Draft ready-to-paste Indeed "To Apply" response**
  Write concise, concrete descriptions covering all 3 Augusto prompt pillars in `augusto_digital_indeed_to_apply.md` and present alongside the live n8n canvas walkthrough.
