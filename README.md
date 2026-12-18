# Healthcare Accommodation Triage & Compliance HITL

An end-to-end **n8n + FastAPI + Hybrid RAG + Human-in-the-Loop (HITL)** clinical accommodation intake triage system with deterministic PHI redaction, multi-agent compliance escalation, SHA-256 hash-chained audit logging, and full **post-trial local portability** via Podman Compose and local Ollama (`qwen2.5-coder:3b`).

> **Synthetic Data Disclaimer:** All fixtures, intake notes, applicant aliases, SSNs, MRNs, dates of birth, and regulatory snippets in this repository are **100% synthetic**. Never submit real Protected Health Information (PHI) or real patient records to demo or trial environments.

---

## Architecture

```mermaid
flowchart TD
    A["POST /webhook/intake-triage"] --> B{"Validate Payload\n(caseId + rawNotes)"}
    B -- Invalid --> B400["Respond 400\nValidation Error"]
    B -- Valid --> C["Redact Synthetic PHI\n(Cloud: JS Code | Local: POST /redact)"]
    C --> D["Eligibility RAG\n(Cloud: Data Table + JS | Local: POST /rag/eligibility)"]
    D --> E["Classify Clinical Triage\n(Cloud: Gateway Gemini | Local: POST /triage/classify -> Ollama)"]
    E --> F{"Risk Gate\nPHI leak OR Urgent OR\nRisk != Green OR RAG < 0.6"}
    F -- "Yellow / Red" --> G["Execute Sub-Workflow:\nEscalate Compliance Guardrail Incident"]
    subgraph SubWorkflow["Workflow 2: Compliance Escalation Sub-Workflow"]
        G1["Retrieve Compliance Runbooks\n(Cloud: Data Table | Local: POST /rag/runbook)"] --> G2["Evaluate Severity\n(SEV-1..3 + Policy)"]
        G2 --> G3["Compliance HITL Sign-Off\n(Wait Form, 24h TTL)"]
        G3 --> G4["Log Compliance Audit\n(Cloud: Data Table | Local: POST /audit)"]
        G4 --> G5["Return Sign-Off Contract"]
    end
    G --> G1
    G5 --> H["Normalize Triage Context"]
    F -- "Green" --> H
    H --> I["Respond 202 Accepted\n(returns resumeUrl)"]
    I --> J["Clinical HITL Review\n(Wait Form, 72h TTL)"]
    J --> K["Log Triage Audit\n(Cloud: Data Table | Local: POST /audit -> SHA-256 SQLite)"]
    K --> L["Read-Only MCP Audit Server\n(python -m app.mcp_server)"]
```

---

## Cloud vs. Local Portability Comparison

| Capability | n8n Cloud (14-Day Trial) | Self-Hosted Local (`compose.yaml`) |
| --- | --- | --- |
| **Workflow Exports** | `workflows/cloud/*.json` | `workflows/local/*.local.json` |
| **PHI Redaction** | Inline n8n JS Code node | `POST http://fastapi:8000/redact` |
| **Eligibility & Runbook RAG** | n8n Cloud Data Tables + JS scorer | `POST http://fastapi:8000/rag/eligibility` & `/rag/runbook` (Hybrid BM25 + keyword boost) |
| **LLM Classification** | n8n Gateway (`gemini-3-flash-preview`) + autoFix parser | `POST http://fastapi:8000/triage/classify` -> Host Ollama (`qwen2.5-coder:3b`) + deterministic fallback |
| **Compliance Sub-Workflow** | `Execute Workflow` (`fyqTghxf5N2A33OC`) | `Execute Workflow` (local imported sub-workflow ID) |
| **Human-in-the-Loop (HITL)** | Native n8n Wait Form (24h compliance / 72h clinical) | Identical native n8n Wait Form (24h compliance / 72h clinical) |
| **Audit Trail** | n8n Cloud Data Tables (`triage_audit_log`, `compliance_audit_log`) | `POST http://fastapi:8000/audit` -> SHA-256 hash-chained SQLite (`audit_log`) |
| **External Credentials** | n8n Cloud account / Gateway | **Zero** Cloud credentials or API keys required |

### Cloud Workflow Reference

- **Workflow 1 (Main):** `Triage clinical accommodation intake` — ID `aPBsl3vOAPbSYVO4`
  - Webhook: `POST https://trexdavis.app.n8n.cloud/webhook/intake-triage`
  - Export: [`workflows/cloud/triage-clinical-accommodation-intake.json`](workflows/cloud/triage-clinical-accommodation-intake.json)
- **Workflow 2 (Sub-Workflow):** `Escalate compliance guardrail incident` — ID `fyqTghxf5N2A33OC`
  - Export: [`workflows/cloud/escalate-compliance-guardrail-incident.json`](workflows/cloud/escalate-compliance-guardrail-incident.json)

---

## 14-Day Post-Trial Local Migration Guide

When your n8n Cloud trial ends, migrate the entire stack locally with **zero Cloud dependencies**:

### 1. Prerequisites

- [Podman](https://podman.io/) + `podman-compose` (or Docker + `docker compose`)
- [Ollama](https://ollama.com/) running on the host (`http://localhost:11434`) with `qwen2.5-coder:3b` pulled:
  ```bash
  ollama pull qwen2.5-coder:3b
  ```

### 2. Start the Local Stack

```bash
podman-compose up -d --build
```

Verify both services are healthy:
```bash
curl -s http://localhost:8000/health
# {"status":"ok","ollama_base_url":"http://host.containers.internal:11434","ollama_model":"qwen2.5-coder:3b"}
```
Open self-hosted n8n at `http://localhost:5678` and complete the initial local owner setup.

### 3. Import & Wire the Local Workflows

1. **Import Workflow 2 (Sub-Workflow) first:**
   - In n8n UI, choose **Workflows -> Import from File** and select:
     `workflows/local/escalate-compliance-guardrail-incident.local.json`
   - **Save** and **Publish / Activate** the workflow.
2. **Import Workflow 1 (Main):**
   - Import `workflows/local/triage-clinical-accommodation-intake.local.json`.
   - Open the **Escalate to Compliance Sub-Workflow** node (`Execute Workflow`).
   - Replace `REPLACE_WITH_LOCAL_COMPLIANCE_WORKFLOW_ID` by selecting **Escalate compliance guardrail incident (Local)** from the workflow dropdown.
   - **Save** and **Publish / Activate** the workflow.

### 4. Smoke-Test Local End-to-End Triage

**Fast Green-path smoke test (immediate `202 Accepted` + Clinical HITL `resumeUrl`):**

```bash
curl -i -X POST http://localhost:5678/webhook/intake-triage \
  -H "Content-Type: application/json" \
  -d @data/fixtures/case_green_routine.json
```

- Expect HTTP `202 Accepted` with `triageTier: "Routine"`, `riskLevel: "Green"`, `escalated: false`, and a `resumeUrl` for the Clinical HITL Review form.
- Open the `resumeUrl` in your browser to submit the HITL review decision, then verify the SHA-256 hash-chained SQLite audit trail:
  ```bash
  curl -s http://localhost:8000/audit/summary/compliance
  ```

**Red-risk compliance escalation test (synthetic PHI + urgent flag):**

```bash
curl -i -X POST http://localhost:5678/webhook/intake-triage \
  -H "Content-Type: application/json" \
  -d @data/fixtures/case_red_phi_urgent.json
```

- Because Workflow 1 invokes **Workflow 2 (Compliance Escalation Sub-Workflow)** synchronously at the Risk Gate, the Red-risk execution pauses first at Workflow 2's **Compliance HITL Sign-Off Form** (open the active execution in the n8n **Executions** tab to approve/sign off), then returns `202 Accepted` with the Clinical HITL `resumeUrl`.

---

## Local FastAPI Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status, configured `OLLAMA_BASE_URL`, and `OLLAMA_MODEL` |
| `POST` | `/redact` | Deterministic synthetic PHI redaction (`SSN`, `MRN`, `DOB`, `EMAIL`, `PHONE`) |
| `POST` | `/rag/eligibility` | Hybrid BM25 + keyword-boost retrieval over `data/eligibility_guidelines.json` |
| `POST` | `/rag/runbook` | Hybrid BM25 + keyword-boost retrieval over `data/compliance_runbooks.json` |
| `POST` | `/triage/classify` | Structured JSON triage via local Ollama with deterministic fallback |
| `POST` | `/audit` | Append a `triage` or `compliance` record to SHA-256 hash-chained SQLite |
| `GET` | `/audit` | List recent audit records (`?limit=50`) |
| `GET` | `/audit/{case_id}` | Retrieve all audit records for a specific `case_id` |
| `GET` | `/audit/summary/compliance` | Aggregate escalation, Red-risk, PHI-leak counts, and hash-chain validity |

---

## Read-Only MCP Audit Server

The repository includes a stdio MCP server ([`app/mcp_server.py`](app/mcp_server.py)) exposing read-only compliance audit tools over the SQLite hash-chained database:

- `list_audit_records(limit=20)` — Returns recent append-only audit records.
- `get_case_audit(case_id)` — Returns all triage and compliance records for a case.
- `get_compliance_summary()` — Returns aggregate counts and `chain_valid` (SHA-256 chain verification).

Run over stdio:
```bash
AUDIT_DB_PATH=./data/audit.db .venv/bin/python -m app.mcp_server
```

---

## Project Structure

```text
n8n-healthcare-triage-hitl/
├── app/
│   ├── main.py          # FastAPI microservice (/redact, /rag/*, /triage/classify, /audit)
│   ├── redactor.py      # Deterministic synthetic PHI redactor (SSN, DOB, MRN, phone, email)
│   ├── rag.py           # Hybrid BM25 + keyword retriever with citations & confidence scoring
│   ├── llm.py           # Local Ollama (qwen2.5-coder:3b) classifier with safety floor & fallback
│   ├── audit.py         # Append-only SHA-256 hash-chained SQLite audit store
│   └── mcp_server.py    # Read-only stdio MCP server for compliance audit queries
├── data/
│   ├── eligibility_guidelines.json   # Public CMS/ADA guideline chunks with section IDs
│   ├── compliance_runbooks.json      # Public HIPAA/safeguarding incident runbooks
│   └── fixtures/                     # Synthetic Green, Yellow, and Red test cases
├── tests/               # 18 pytest unit and integration tests
├── workflows/
│   ├── cloud/           # Exported n8n Cloud workflow JSONs
│   └── local/           # Zero-Cloud-dependency self-hosted n8n workflow JSONs
├── compose.yaml         # Podman / Docker Compose stack (n8n + FastAPI -> host Ollama)
└── Dockerfile           # FastAPI container image
```

---

## Development & Tests

```bash
.venv/bin/pytest -v
```

---

## Author

**Trex Davis** — AI & Workflow Developer  
[LinkedIn](https://www.linkedin.com/in/trex-d) • [GitHub](https://github.com/trexadavis-prog)
