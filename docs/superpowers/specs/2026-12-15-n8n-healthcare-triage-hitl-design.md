# Design Spec: `n8n-healthcare-triage-hitl` (Unified Two-Workflow System + Local Portability)

**Date:** 2026-12-15  
**Target Role:** AI Workflow Engineer and Developer — Augusto Digital  
**Repo Path:** `/home/tlad/.gemini/antigravity/scratch/n8n-healthcare-triage-hitl`  
**Live n8n Instance:** `https://trexdavis.app.n8n.cloud` (Personal project, folder: `Healthcare Triage HITL`)

---

## 1. Intent & Why

Build a real, runnable portfolio system that closes the user's `n8n` gap through hands-on execution while directly demonstrating every core and bonus requirement of the Augusto Digital posting:
- **n8n.io + Python** automation (webhooks, REST APIs, sub-workflows, structured AI classification & summarization)
- **Human-in-the-Loop (HITL)** pause/resume review and approval gates before final action
- **RAG** over public CMS/ADA eligibility guidelines and HIPAA/safeguarding runbooks with explicit source citations
- **MCP** tool surface for querying audit records and triage status
- **Healthcare & accommodation domain** authentic to the user's background (disability/accommodation coordination, confidential customer data handling, safeguarding/HITL gates) using **100% synthetic data** (zero real PHI).

### Critical Portability Constraint
The user is on a **14-day n8n Cloud trial**. Everything built live on `trexdavis.app.n8n.cloud` must run **100% locally at \$0/month** once the trial ends via self-hosted `n8n` + Python FastAPI + host Ollama (`qwen2.5-coder:3b`) in Podman/Docker Compose, with **zero Cloud-only dependencies** required in the local variant.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Two connected n8n workflows live on n8n Cloud** (`Healthcare Triage HITL` folder), validated, tested end-to-end, and published:
   - **Workflow 1 — Clinical & Accommodation Intake Triage** (`Triage clinical accommodation intake`)
   - **Workflow 2 — Compliance & Guardrail Escalation Sub-Workflow** (`Escalate compliance guardrail incident`)
2. **Turnkey local Python + Podman stack** in `n8n-healthcare-triage-hitl`:
   - Python **FastAPI** service providing:
     - `/redact` — Deterministic synthetic PHI redaction (names, DOBs, SSNs, phone/email, MRNs) returning redacted text + redaction manifest + PHI-leak risk flag
     - `/rag/eligibility` — Hybrid BM25 + TF-IDF/keyword RAG over bundled public CMS/ADA eligibility guideline chunks with section IDs, citations, and confidence score
     - `/rag/runbook` — Hybrid RAG over bundled HIPAA/safeguarding incident response runbooks with citations
     - `/triage/classify` — Local Ollama (`qwen2.5-coder:3b`) structured JSON classification + cited summary (fallback-safe)
     - `/audit` (POST/GET) — Append-only SQLite immutable audit log (SHA-256 hash-chained records)
     - `/mcp` (or stdio MCP server `mcp_server.py`) — Read-only MCP tools (`list_audit_records`, `get_case_audit`, `get_compliance_summary`) for querying triage & escalation history
   - **`compose.yaml`** (Podman/Docker compatible) running self-hosted `n8n` + `fastapi`, wired to host Ollama via `host.containers.internal:11434` (`extra_hosts: ["host.containers.internal:host-gateway"]`).
   - **Exported `.json` workflows** in two cleanly documented folders:
     - `workflows/cloud/` — Exact exports from `trexdavis.app.n8n.cloud` (uses n8n Gateway credits + n8n Data Tables).
     - `workflows/local/` — Self-hosted importable `.json` equivalents wired to `http://fastapi:8000` + SQLite audit log + local Ollama (`qwen2.5-coder:3b`), requiring zero paid API keys.
3. **Hands-on n8n walkthrough** of the live canvas so the user understands every node, expression, HITL pause/resume, and sub-workflow contract.
4. **Tailored Augusto Digital resume + Indeed "To Apply" response** (executed in Phase 2 after the project is built and verified).

### Non-Goals
- Processing any real patient data or real PHI (strictly synthetic test fixtures only).
- Integrating with live EHR systems (Epic/Cerner) or live email/Slack accounts unless the user adds credentials later.
- Deploying FastAPI to a paid cloud host during this session.

### Anti-Goals
- A "toy" 3-node workflow with no error handling, no HITL pause/resume, or mocked-out RAG.
- Cloud-locked workflows that break after the 14-day trial ends.
- Inventing unverified claims or unsaved-project bullets on the resume.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs | Decision |
|---|---|---|---|
| **1. Cloud-native live n8n + Local Python/FastAPI/Podman repo** | Build & run both workflows live on `trexdavis.app.n8n.cloud` using Gateway LLM credits + Data Tables + Wait/Form HITL; build the complete Python FastAPI (PHI redaction + Hybrid RAG + MCP + SQLite audit) + `compose.yaml` + local-portable `.json` workflows in the repo. | Runs live immediately on Cloud with zero tunnels/API keys; requires maintaining a clean `workflows/local/` variant alongside `workflows/cloud/` exports so post-trial local transition is seamless. | **Selected** |
| **2. n8n Cloud → Tunneled local FastAPI** | Expose local FastAPI + Ollama via Cloudflare Tunnel / ngrok so n8n Cloud calls the laptop directly. | Single workflow definition, but breaks whenever the laptop sleeps or the tunnel drops; fragile for live demos. | Rejected |
| **3. Local Podman stack only (+ Cloud mirror)** | Run everything locally first via Podman Compose. | \$0 self-contained from minute one, but delays hands-on n8n Cloud canvas experience and doesn't leverage the connected n8n MCP plugin directly. | Rejected |

---

## 4. Architecture & Data Contracts

### 4.1 Workflow 1: `Triage clinical accommodation intake`

**Trigger:** `Webhook` (`POST /intake-triage`, `responseMode: 'responseNode'`)  
**Input Payload (Synthetic JSON):**
```json
{
  "caseId": "CASE-2026-001",
  "intakeChannel": "portal",
  "applicantAlias": "Patient-A",
  "rawNotes": "Synthetic referral note containing optional redaction triggers (e.g. DOB 04/12/1988, SSN 123-45-6789) and clinical/ADA accommodation details.",
  "requestedAccommodation": "Extended exam/appointment scheduling and mobility transport",
  "documentsAttached": ["referral_letter.pdf"]
}
```

**Flow (Cloud-native version on `trexdavis.app.n8n.cloud`):**
1. **Validate & Redact Synthetic PHI** — Validate required fields (`caseId`, `rawNotes`, `requestedAccommodation`); return `400` via Respond to Webhook if invalid. Redact synthetic PHI patterns (SSN, DOB, phone, email, MRN) and compute `phiLeakDetected` + `redactedFields` count. *(Builder call: in Cloud, implement deterministic regex redaction in a compact Code node with explicit justification in node notes; in `workflows/local/`, delegate to `POST http://fastapi:8000/redact`.)*
2. **Retrieve Eligibility Guidelines (RAG)** — Query the `eligibility_guidelines` n8n Data Table (seeded with public CMS/ADA guideline chunks + keywords/section IDs), score relevance against the redacted intake, and return top-3 cited guideline snippets + `ragConfidence` (0.0–1.0). *(In `workflows/local/`, calls `POST http://fastapi:8000/rag/eligibility`.)*
3. **Classify & Summarize with Citations (LLM)** — Use n8n Gateway-backed Chat Model (`@n8n/n8n-nodes-langchain.lmChatOpenAi` or `lmChatGoogleGemini`, structured JSON output) to produce:
   - `triageTier`: `"Routine" | "Expedited" | "Missing Docs"`
   - `riskLevel`: `"Green" | "Yellow" | "Red"`
   - `urgentClinicalFlag`: `boolean`
   - `citedSummary`: concise summary referencing exact guideline `[SECTION-ID]` citations
   - `missingDocuments`: `string[]`
   - `recommendedAction`: `string`
   *(In `workflows/local/`, calls `POST http://fastapi:8000/triage/classify` backed by Ollama `qwen2.5-coder:3b`.)*
4. **Risk Gate (`If` node)** — Check escalation condition:
   `phiLeakDetected === true || urgentClinicalFlag === true || riskLevel !== 'Green' || ragConfidence < 0.6`
   - **True (Yellow/Red Risk):** Call **Workflow 2** (`Execute Workflow` sub-workflow: `Escalate compliance guardrail incident`) passing the structured incident payload, and capture `complianceSignOff` result.
   - **False (Green Risk):** Proceed directly to Clinical HITL Approval.
5. **HITL Review & Approval Gate (`Wait` node — `on: 'form'`)** — Pauses execution and presents a review form showing the redacted summary, triage tier, guideline citations, and (if escalated) compliance sign-off status. Reviewer chooses:
   - `decision`: `"Approve" | "Edit" | "Request Missing Docs"`
   - `reviewerName`: string
   - `reviewerNotes`: string
   *(Note: Return an immediate `202 Accepted` JSON response with `caseId`, `triageTier`, `riskLevel`, and `resumeUrl` before the Wait node—or respond after approval for synchronous tests. Builder call: respond `202 Accepted` with the HITL `resumeUrl` before `Wait` so webhook callers never time out while a human reviews!)*
6. **Immutable Audit Log (`Data Table` insert)** — Append finalized record to `triage_audit_log` Data Table (`caseId`, `triageTier`, `riskLevel`, `phiLeakDetected`, `ragConfidence`, `citations`, `escalated`, `complianceDecision`, `hitlDecision`, `reviewerName`, `reviewerNotes`, `loggedAt`). *(In `workflows/local/`, `POST http://fastapi:8000/audit` appends to hash-chained SQLite.)*
7. **Error Handling** — Fallible nodes configured with `onError: 'continueErrorOutput'` wired to a structured error response (`500`) + audit log failure entry.

---

### 4.2 Workflow 2: `Escalate compliance guardrail incident` (Sub-Workflow)

**Trigger:** `Execute Workflow Trigger` (`Define Below` explicit input schema — never passthrough):
- `caseId` (string)
- `riskLevel` (string: `Yellow` | `Red`)
- `phiLeakDetected` (boolean)
- `urgentClinicalFlag` (boolean)
- `ragConfidence` (number)
- `redactedSummary` (string)
- `redactedFields` (string)

**Tags:** `subworkflow`, `healthcare`, `compliance`

**Flow (Cloud-native version):**
1. **Severity Gate (LLM / Deterministic Guardrail)** — Classify incident severity (`SEV-1 Critical`, `SEV-2 High`, `SEV-3 Advisory`) and identify violated guardrail policy (`PHI_EXPOSURE`, `URGENT_CLINICAL_FLAG`, `LOW_RAG_CONFIDENCE`).
2. **Retrieve Compliance Runbook (RAG)** — Query the `compliance_runbooks` n8n Data Table (seeded with public HIPAA / safeguarding incident response runbook sections) and attach cited mitigation steps (`[HIPAA-IR-01]`, `[SAFEGUARD-02]`, etc.). *(In `workflows/local/`, calls `POST http://fastapi:8000/rag/runbook`.)*
3. **Compliance HITL Sign-Off Gate (`Wait` node — `on: 'form'`)** — Dedicated compliance reviewer sign-off (`Cleared to Proceed`, `Hold for Redaction Audit`, `Escalate to Clinical Director`) + reviewer name + rationale. *(For fast automated testing in Workflow 1, also supports a `skipWaitForTest` boolean or `test_workflow` pinning.)*
4. **Log Compliance Incident (`Data Table` insert)** — Append immutable row to `compliance_audit_log` Data Table and return structured `{ incidentId, severity, runbookCitations, complianceDecision, complianceReviewer }` back to Workflow 1.

---

### 4.3 Local Python FastAPI + RAG + MCP Service (`n8n-healthcare-triage-hitl`)

Directory layout:
```text
n8n-healthcare-triage-hitl/
├── compose.yaml                     # Podman/Docker Compose: self-hosted n8n + fastapi (wired to host Ollama :11434)
├── .env.example                     # OLLAMA_BASE_URL, OLLAMA_MODEL=qwen2.5-coder:3b, AUDIT_DB_PATH
├── README.md                        # Architecture diagram, Cloud vs Local guide, 14-day post-trial migration steps
├── docs/superpowers/specs/          # Design spec & implementation plan
├── data/
│   ├── eligibility_guidelines.json  # Public CMS/ADA synthetic-friendly guideline chunks with section IDs
│   ├── compliance_runbooks.json     # Public HIPAA/safeguarding runbook chunks with section IDs
│   └── fixtures/                    # 3 synthetic test cases (Green Routine, Yellow Missing Docs/Low Conf, Red PHI+Urgent)
├── app/
│   ├── main.py                      # FastAPI app (/health, /redact, /rag/eligibility, /rag/runbook, /triage/classify, /audit)
│   ├── redactor.py                  # Deterministic synthetic PHI redactor (SSN, DOB, phone, email, MRN)
│   ├── rag.py                       # Hybrid BM25 + token-overlap retriever with citations & confidence scoring
│   ├── llm.py                       # Ollama client (qwen2.5-coder:3b) with structured JSON schema + deterministic fallback
│   ├── audit.py                     # Append-only SQLite audit log with SHA-256 hash chaining
│   └── mcp_server.py                # FastMCP / stdio MCP server exposing audit & compliance query tools
├── tests/                           # pytest suite (TDD: redactor, RAG citations, audit hash-chain, FastAPI endpoints, MCP tools)
└── workflows/
    ├── cloud/                       # Exported JSON from trexdavis.app.n8n.cloud
    └── local/                       # Local self-hosted n8n JSON wired to http://fastapi:8000 (zero Cloud deps)
```

---

## 5. Verification Plan

1. **Python TDD & Verification:** `pytest` passes for PHI redactor, Hybrid RAG citations/confidence, SHA-256 audit log, FastAPI endpoints, and MCP server tools.
2. **n8n Cloud Validation & Testing:**
   - `validate_workflow` + `get_workflow_details` connection check on both workflows.
   - Run `test_workflow` / live webhook tests across 3 synthetic fixtures:
     - **Case 1 (Green / Routine):** Clean intake -> cited RAG summary -> HITL Wait -> Approve -> Audit Log.
     - **Case 2 (Yellow / Missing Docs):** Incomplete intake -> low RAG confidence -> Sub-workflow escalation -> HITL Request Missing Docs -> Audit Log.
     - **Case 3 (Red / PHI + Urgent):** Intake with synthetic SSN/DOB + urgent clinical flag -> PHI redacted -> Sub-workflow SEV-1 escalation -> Compliance HITL -> Audit Log.
3. **Local Portability Check:** Verify `workflows/local/*.json` are valid n8n workflow JSONs, `compose.yaml` validates cleanly with `podman-compose config`, and FastAPI serves live requests against local Ollama (`qwen2.5-coder:3b`).

---

## 6. Builder Calls (Made for Your Review)

- **Folder placement:** Create `Healthcare Triage HITL` folder in your personal n8n Cloud project (`Ngk0Z2UbxeIQ3X2Z`) for both workflows.
- **Webhook responsiveness with HITL:** Return `202 Accepted` with the HITL `resumeUrl` immediately before the `Wait` form node so HTTP callers never time out waiting for human approval.
- **Cloud LLM model:** Use n8n Gateway credits (`@n8n/n8n-nodes-langchain.lmChatGoogleGemini` or `lmChatOpenAi`) on Cloud so zero API keys are needed today, while `workflows/local/` uses your local Ollama `qwen2.5-coder:3b` via FastAPI at \$0.
- **Phase 2 (Resume & Indeed Blurb):** Wait until `n8n-healthcare-triage-hitl` is built and verified so every resume bullet and "To Apply" example cites real, tested behavior.
