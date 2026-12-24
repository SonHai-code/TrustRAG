# TrustRAG - microservices edition

Nine folders, each is **its own Git repo and its own Docker image** (push them with `trustrag-infra/scripts/push-all.sh`).
This replaces the single-container layout in the parent folder (`api/`, `ingestion/`, `Dockerfile.azure`), which is kept for reference.

| Folder | Role |
|---|---|
| `trustrag-ui` | React chat UI + nginx reverse proxy (public) |
| `trustrag-gateway-service` | RAG API: hybrid retrieval, gating, LLM, citations (no ML model) |
| `trustrag-embedding-service` | bge-m3 dense + sparse vectors, the only place the model is loaded |
| `trustrag-reranker-service` | cross-encoder reranking (optional, degrades gracefully) |
| `trustrag-mcp-server` | MCP server exposing retrieval as tools (`search_legal_documents`, `get_article`, `list_documents`) |
| `trustrag-agent-service` | LangGraph agent: route, retrieve, grade, rewrite/retry, answer, verify (Phase 4) |
| `trustrag-ingestion-service` | cloud ingestion: Blob + Queue -> parse/chunk -> embedding service -> Qdrant (Azure Container Apps Job) |
| `trustrag-user-service` | accounts: register / login / sessions / saved conversations (Go + MongoDB), see `trustrag-infra/docs/ACCOUNTS-GUIDE.md` |
| `trustrag-infra` | docker-compose, Azure CLI + Portal deployment, architecture doc |

Start with `trustrag-infra/README.md` and `trustrag-infra/docs/ARCHITECTURE.md`.

Compatibility: the Qdrant collection layout is unchanged (named vectors `dense` + sparse `bm25`) and the point ids are the
same, so your existing Qdrant Cloud data keeps working; re-uploading a document updates it in place.
