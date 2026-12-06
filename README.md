# Veridian CounselBot

Hybrid legal RAG application with role-based and matter-based access control.

## Stack

- FastAPI and JWT authentication
- Qdrant hybrid dense + BM25 retrieval
- Cross-encoder reranking
- LangChain SQL RAG
- Docling document ingestion
- Next.js and Tailwind UI

## Requirements

- Python 3.12
- Node.js 20+
- Groq API key
- A strong JWT secret

## Setup

From `legal_chatbot/`, create a `.env` file:

```env
JWT_SECRET_KEY=replace-with-a-long-random-secret
GROQ_API_KEY=replace-with-your-groq-key
HF_TOKEN=replace-with-your-huggingface-token
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

Install and run the backend:

```powershell
python -m pip install -r requirements.txt
uvicorn rag.app:app --reload --host 0.0.0.0 --port 8000
```

Install and run the frontend:

```powershell
cd ui
npm install
npm run dev
```

Open `http://localhost:3000`. Backend documentation is available at `http://localhost:8000/docs`.

## Demo Accounts

All passwords are `demo@123`.

| Username       | Role               | Matters          |
| -------------- | ------------------ | ---------------- |
| gc.sharma      | general_counsel    | `*`              |
| adv.rao        | corporate_counsel  | MTR-017          |
| adv.nair       | corporate_counsel  | MTR-031          |
| adv.khan       | litigation_counsel | MTR-031, MTR-044 |
| adv.iyer       | litigation_counsel | MTR-044          |
| comp.deshpande | compliance_officer | MTR-023          |
| comp.bose      | compliance_officer | None             |
| para.sneha     | paralegal          | MTR-017          |

## Architecture

```mermaid
flowchart LR
    U[User] --> L[Login]
    L --> T[Signed JWT]
    T --> C[POST /chat]
    C --> I[Identity from JWT]
    I --> R{Question route}
    R -->|Analytical| S[SQL RAG]
    R -->|Document| H[Hybrid dense + sparse retrieval]
    H --> X[Cross-encoder rerank]
    S --> V[Role-filtered matter-scoped database]
    X --> F[Role and matter filtered chunks]
    V --> A[LLM answer]
    F --> A
```

## API

- `POST /login`: accepts JSON `{ "username", "password" }` and returns a signed token.
- `GET /me`: returns the authenticated role, matters, collections, and SQL access.
- `GET /collections/{role}`: returns document collections for a role.
- `GET /health`: public health check.
- `POST /chat`: accepts only JSON `{ "question" }`; identity is taken from the JWT.

`/chat` returns:

```json
{
  "answer": "string",
  "sources": [],
  "retrieval_type": "hybrid_rag",
  "role": "corporate_counsel",
  "access_status": "ok"
}
```

`access_status` is `ok`, `role_restricted`, or `no_accessible_results`.

## Access Rules

- SQL RAG is available only to `general_counsel` and `corporate_counsel`.
- `general_counsel` may query `litigation_cases`.
- `corporate_counsel` may query `contracts_register`.
- Matter-scoped documents and SQL rows exclude unauthorized matter IDs.
- Matter-wall responses use `no_accessible_results` and contain no restricted sources or matter names.

## Verified Tests

| Test                                     | Result                              |
| ---------------------------------------- | ----------------------------------- |
| Corporate counsel asked litigation SQL   | `role_restricted`, no sources       |
| Compliance officer asked about contracts | `role_restricted`, no sources       |
| Adv. Nair asked for Falcon findings      | `no_accessible_results`, no sources |
| Adv. Rao asked for Falcon findings       | `ok`, permitted contract source     |
| Adv. Rao: active MTR-017 contracts       | 4                                   |
| Adv. Nair: active MTR-017 contracts      | 0                                   |
| General counsel: open litigation cases   | 23                                  |
| General counsel: total litigation claim  | INR 39,397.2 lakh                   |
| Corporate counsel: litigation aggregate  | `role_restricted`                   |
