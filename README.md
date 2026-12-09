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

From the repository root (`enterprise-rbac-hybrid-rag/`), create a `.env` file:

```env
JWT_SECRET_KEY=replace-with-a-long-random-secret
GROQ_API_KEY=replace-with-your-groq-key
HF_TOKEN=replace-with-your-huggingface-token
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

Install and run the backend:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "rag"
python -m uvicorn rag.app:app --host 0.0.0.0 --port 8000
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
flowchart TD
    U[User] --> L[POST /login] --> T[Signed JWT: role + matters]
    T --> C[POST /chat: question only]
    C --> R{Semantic router}
    R -->|sql:table| SQ{Role may use table?}
    R -->|doc:collection or no match| DQ{Role may use collection?}
    SQ -->|No| X[role_restricted]
    DQ -->|No| X
    SQ -->|Yes| S[SQL RAG on matter-scoped copy of the DB]
    DQ -->|Yes| H[Hybrid search: dense + BM25, filtered by access_roles and matter_id]
    H --> K[Cross-encoder rerank: top 3 above score cutoff]
    K -->|none left| N[no_accessible_results]
    K --> A[LLM answer with sources]
    S --> A
```

## Design

**Ingestion** (`rag/ingestor.py`). `manifest.json` is the source of truth. Each document is chunked with Docling and every chunk is stored in Qdrant with its metadata: `collection`, `access_roles`, `matter_id`, `doc_id`, `source_document` and `section_title`. The document title is added to each chunk's text so every chunk carries document-level context. Dense and BM25 sparse vectors are stored together. Re-ingesting a document first deletes its old chunks by `doc_id`, so `POST /ingest` (general counsel only) is safe to run repeatedly.

**Semantic router and utterances** (`rag/utterances.json`, `DocumentRetriever.route`). `utterances.json` holds example questions per SQL table (`contracts_register`, `litigation_cases`) and per document collection (`general`, `contracts`, `litigation`, `compliance`, `ip`). Each group becomes one route, named `sql:<table>` or `doc:<collection>`, using `semantic-router` with a MiniLM encoder (`aggregation="max"`, `confidence_threshold=0.4`, chosen by testing on a labelled set of questions). So one step decides both the retrieval type (SQL or documents) and what the question is about. If no route is confident, the question goes to the access-filtered document search.

**Role-based access.** The role comes only from the JWT, never from the request body. The routed table or collection is checked against the role's allowed list (`ROLE_SQL_TABLES`, `ROLE_COLLECTIONS`). If it isn't allowed, the response is `role_restricted`, naming the role and what it may use, and no retrieval happens. The router decides which message to show; it is not what protects the data. That is done by the filters below.

**Matter walls.** Document search filters on `access_roles` and `matter_id` inside the Qdrant query, so restricted chunks are never returned. For SQL, the generated query runs only against an in-memory copy of the table that contains the user's matters plus `NONE` rows, so counts and totals cannot include hidden rows.

**Reranking.** Hybrid search fetches 10 candidates. A cross-encoder (`ms-marco-MiniLM-L-6-v2`) scores each one against the question, and the top 3 are kept if their score is at least 0. If none pass, the response is `no_accessible_results` with no sources. This is also what a matter wall produces, so it looks the same as a question about a document that doesn't exist. Reranker scores are logged.

**Answer generation.** Retrieved chunks, or the SQL result, go to the LLM with instructions to answer only from that context. SQL generation uses a low reasoning effort and rejects any output that is not a single `SELECT`.

## Retrieval Comparison

Rank of the document that holds the answer in each method's top 10 (1 = best), run as `general_counsel` so no document is hidden. Generated by `python rag/compare_retrieval.py` with `PYTHONPATH=.`. The first two queries are identifiers that appear only in body text; the rest are paraphrases.

| Query                                                             | Expected document                               | Dense-only    | Hybrid | Hybrid + rerank |
| ----------------------------------------------------------------- | ----------------------------------------------- | ------------- | ------ | --------------- |
| HL-2026-0447                                                      | Project_Harbor_Investigation_Interim_Report.pdf | 8             | 2      | 1               |
| CS(COMM) 388/2026                                                 | NovaGen_Patent_Dispute_Strategy_Note.pdf        | not in top 10 | 2      | 1               |
| What does Clause 6.3 say about immediate termination?             | Vendor_MSA_Template.pdf                         | 1             | 1      | 1               |
| How long do we have to challenge an arbitral award in court?      | Court_Filing_and_Limitation_Guide.pdf           | 1             | 1      | 1               |
| Who must approve settling a dispute for 5 crore?                  | Settlement_Authority_Matrix.pdf                 | 1             | 1      | 1               |
| Can insiders trade shares just before quarterly results come out? | Insider_Trading_Code.pdf                        | 1             | 1      | 1               |

**Observation:** dense-only fails on exact identifiers: it ranked the Harbor report 8th for the hotline complaint ID and missed the NovaGen note entirely for the case number. Adding BM25 lifted both to 2nd, and the cross-encoder then moved them to 1st. On the paraphrased questions all three methods already ranked the right document first, so dense search alone is enough there and hybrid does not hurt it. The documents are small, so these results show the benefit of keyword matching and reranking on identifiers but cannot show reranking separating close competitors.

## Tool Substitutions

- **Groq (`openai/gpt-oss-120b`) as the cloud LLM:** hosted inference with a free tier; used for both SQL generation and answers.
- **In-memory SQLite copy instead of database views:** each SQL request copies only the rows the user's matters allow into a throwaway database, so the LLM-generated query never touches the raw tables.
- **`semantic-router` for question routing:** a MiniLM-based router picks the SQL table or document collection so role refusals can name the role and its allowed collections.
- **Local Qdrant (on-disk) with `Qdrant/bm25` via FastEmbed:** no server to run; dense and BM25 sparse vectors live in one collection.
- **`all-MiniLM-L6-v2` embeddings and `ms-marco-MiniLM-L-6-v2` reranker:** small CPU-friendly models.

## API

- `POST /login`: accepts JSON `{ "username", "password" }` and returns a signed token.
- `GET /me`: returns the authenticated role, matters, collections, and SQL access.
- `GET /collections/{role}`: returns document collections for a role.
- `GET /health`: public health check.
- `POST /chat`: accepts only JSON `{ "question" }`; identity is taken from the JWT.
- `POST /ingest`: rebuilds the vector store from `manifest.json`; `general_counsel` only. Returns '{"chunk ingested":n}', or a 500 error if
  ingestion fails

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

## Testing Evidence

All screenshots were taken in the UI at `http://localhost:3000`, logged in as the user shown in the header. Each response card shows the retrieval type, the role and, when it isn't `ok`, the access status.

### Home screen

![Home screen with the 8 demo accounts](docs/screenshots/01-home-screen.png)

### Role-based blocks

The role comes from the JWT. A question aimed at a collection or table the role can never use is refused before any retrieval, and no sources are returned.

**1. Paralegal asks for litigation content** (`para.sneha`)

Question: _What is the settlement approval limit for litigation matters?_
Result: `role_restricted`. The paralegal role can use only the `contracts` and `general` collections.

![para.sneha is role restricted from litigation](docs/screenshots/02-role-paralegal-litigation.png)

**2. Compliance officer asks for contract content** (`comp.bose`)

Question: _What is the standard position for non-solicitation of employees in an NDA?_
Result: `role_restricted`. The compliance officer role can use only the `compliance` and `general` collections.

![comp.bose is role restricted from contracts](docs/screenshots/03-role-compliance-contract.png)

**3. Corporate counsel asks for litigation SQL** (`adv.rao`)

Question: _How many litigation cases are currently open?_
Result: `role_restricted` with the message _"As corporate_counsel, you can run analytical queries only on: contracts_register."_

![adv.rao is role restricted from litigation SQL](docs/screenshots/03b-role-corporate-litigation-sql.png)

### Matter-based blocks (same role, different matters)

Both users hold the same role and ask the same question. Only the matter assignment differs.

**4. Project Falcon (MTR-017)**: _What are the key findings from the Project Falcon due-diligence review?_

`adv.nair` (corporate counsel, MTR-031 only) gets `no_accessible_results`: the same neutral message as for a document that does not exist, with no sources and no matter name.

![adv.nair gets no accessible results for Falcon](docs/screenshots/04-matter-falcon-adv-nair.png)

`adv.rao` (corporate counsel, MTR-017) gets the memo's substantive findings.

![adv.rao gets the Falcon findings](docs/screenshots/05-matter-falcon-adv-rao.png)

**5. Meridian arbitration (MTR-031)**: _What are the key recommendations in the Meridian arbitration strategy memo?_

`adv.iyer` (litigation counsel, MTR-044 only) gets `no_accessible_results`.

![adv.iyer gets no accessible results for Meridian](docs/screenshots/06-matter-meridian-adv-iyer.png)

`adv.khan` (litigation counsel, MTR-031 and MTR-044) gets the recommendations, with `Meridian_Arbitration_Strategy_Memo.pdf` cited as the source.

![adv.khan gets the Meridian recommendations](docs/screenshots/07-matter-meridian-adv-khan.png)

### SQL aggregate that differs by user

**6. Active contracts for MTR-017**: _How many active contracts are associated with MTR-017?_

The generated SQL runs against an in-memory copy of `contracts_register` that holds only the rows the user's matters allow, so the count differs.

`adv.rao` (MTR-017): 4 active contracts.

![adv.rao sees 4 active MTR-017 contracts](docs/screenshots/08-sql-adv-rao.png)

`adv.nair` (MTR-031): no active contracts.

![adv.nair sees no MTR-017 contracts](docs/screenshots/09-sql-adv-nair.png)
