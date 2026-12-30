from pathlib import Path
from typing import Literal
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def asyncpg_url(url: str) -> str:
    """The URL in the form SQLAlchemy's asyncpg dialect accepts. Hosted
    Postgres hands out libpq URLs: a `postgres://` or `postgresql://`
    scheme, `sslmode=require` (asyncpg's keyword is `ssl`) and
    `channel_binding`, which asyncpg rejects as an unknown argument."""
    parts = urlsplit(url)
    scheme = parts.scheme
    if scheme in {"postgres", "postgresql"}:
        scheme = "postgresql+asyncpg"
    if scheme != "postgresql+asyncpg":
        return url
    query: list[tuple[str, str]] = []
    for key, value in parse_qsl(parts.query, keep_blank_values=True):
        if key == "sslmode":
            query.append(("ssl", value))
        elif key != "channel_binding":
            query.append((key, value))
    return urlunsplit(parts._replace(scheme=scheme, query=urlencode(query)))


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "normeon"
    environment: str = "development"
    # A provider's URL can be pasted as given (e.g. Neon's
    # `postgresql://...?sslmode=require`): see `asyncpg_url`.
    database_url: str = "postgresql+asyncpg://normeon:normeon@localhost:5432/normeon"
    log_level: str = "INFO"
    # The built frontend (`dist/frontend/browser`). When set, the API also
    # serves the app, so a deployment is one origin (core/spa.py).
    static_dir: Path | None = None

    @field_validator("database_url")
    @classmethod
    def _asyncpg_database_url(cls, value: str) -> str:
        return asyncpg_url(value)

    # `gemini` embeds at Google (set `embedding_model=gemini-embedding-2`
    # and `embedding_api_key`), so the process needs no torch (ADR 0005).
    embedding_provider: Literal["e5_local", "e5_api", "gemini"] = "e5_local"
    embedding_model: str = "intfloat/multilingual-e5-large"
    embedding_dim: int = 1024
    embedding_api_base_url: str | None = None
    embedding_api_key: str | None = None

    # Retrieval. `retrieval_strategy` picks which chunking to search over
    # (the two are ingested side by side); the eval matrix flips
    # it. `hnsw_ef_search` is pgvector's per-session recall/latency knob --
    # below ~20 recall collapses, above ~100 costs latency for nothing.
    retrieval_strategy: Literal["fixed_500", "structural"] = "structural"
    retrieval_top_k: int = 10
    hnsw_ef_search: int = 40
    # Cutoff for the trigram fallback branch that runs when a query names a
    # code ("LH-3.2.1", "UN R79"): pg_trgm.word_similarity_threshold for
    # `:code <% content_norm`. 0.5 tolerates a little spacing/spelling drift.
    trgm_code_threshold: float = 0.5
    # Full-text match on all of the question's terms or on any of them.
    # "all" finds nothing for a question that names one word
    # the text does not use; "any" lets ts_rank_cd sort it out.
    fts_match: Literal["all", "any"] = "all"

    # Hybrid retrieval: fuse the vector, full-text and trigram
    # rankings with Reciprocal Rank Fusion. `hybrid_candidate_k` is how
    # many hits to pull from each branch before fusing; `hybrid_top_k` how
    # many fused hits to keep (the reranker narrows further, so this
    # stays wide). `rrf_k` dampens the weight of top ranks -- 60 is the
    # RRF paper's value. The three weights scale each branch's
    # contribution; all four are experiment-matrix variables.
    hybrid_candidate_k: int = 40
    hybrid_top_k: int = 40
    rrf_k: int = 60
    rrf_weight_vector: float = 1.0
    rrf_weight_fts: float = 1.0
    rrf_weight_trgm: float = 1.0

    # Reranking + context selection. The reranker re-scores the
    # hybrid candidates jointly against the query; `reranker_provider =
    # "noop"` is the matrix's "off" cell. `rerank_top_k` is how many
    # survive the rerank. Context selection then fills a token budget
    # (not a fixed chunk count), skipping a `section_path` already
    # represented. All four are experiment-matrix variables.
    reranker_provider: Literal["noop", "cross_encoder"] = "cross_encoder"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    # Token cap for one (query, chunk) pair. Without it sentence-
    # transformers falls back to the tokenizer's own limit -- 8192 for
    # bge-reranker-v2-m3 -- so every chunk is scored in full and cost
    # grows with chunk length. 512 is the model authors' own default
    # (FlagEmbedding's `compute_score`) and what docs/FAILURE-MODES.md
    # describes; a matrix variable like the rest of this block.
    reranker_max_length: int = 512
    rerank_top_k: int = 8
    context_token_budget: int = 4000

    # Generation. The answer prompt is a versioned file in
    # backend/prompts/, loaded by `answer_prompt_name`; its sha256 is
    # logged with every answer. The LLM seam is deliberately thin -- one
    # OpenAI-compatible wire format reaches most hosted models -- no
    # provider SDK needed.
    # `llm_provider = "fake"` is the offline default: a deterministic
    # canned answer, no network, no key. `openai_compatible` needs
    # `llm_api_base_url` (+ usually `llm_api_key`) and `llm_model`.
    llm_provider: Literal["fake", "openai_compatible"] = "fake"
    llm_model: str = ""
    llm_api_base_url: str | None = None
    llm_api_key: str | None = None
    llm_temperature: float = 0.0
    # Room for a long cited answer (lists of rules run to ~700 tokens); a
    # reply that still hits it is shown marked as incomplete.
    llm_max_tokens: int = 1500
    llm_timeout_s: float = 30.0
    llm_call_deadline_s: float = 120.0
    llm_stream_first_token_s: float = 60.0
    llm_stream_idle_s: float = 30.0
    llm_max_retries: int = 2
    answer_prompt_name: str = "answer_de.v2"

    # Abstention + resilience. If the top reranked chunk's score
    # is below this, `generate_answer` answers NICHT_GEFUNDEN without
    # calling the LLM at all -- the cost-saving "abstained_pre_generation"
    # path. NOTE: the raw score's scale depends on `reranker_provider` --
    # `min_rerank_score_for_answer` applies only to a reranker whose scores
    # measure relevance (`Reranker.scores_relevance`): the cross-encoder's
    # are probabilities in [0, 1]; the no-op reranker passes on fused RRF
    # ranks, which the gate ignores -- there only an empty retrieval stops
    # the LLM. 0.3 comes from replaying the gate over the cross-encoder eval
    # runs (scripts/sweep_confidence_gate.py, docs/EVALUATION.md): up to 0.5
    # it costs no correct answer, the lowest correct one scored 0.529, so
    # 0.3 keeps a margin and still skips the LLM on a few hopeless
    # questions. `llm_max_retries` bounds the OpenAI-compatible adapter's
    # `tenacity` retry budget for transient failures (timeouts, connection
    # errors, 5xx) -- a 4xx is never retried. `llm_timeout_s` bounds each
    # network read, `llm_call_deadline_s` a whole attempt; a stream has no
    # total cap, only `llm_stream_first_token_s` to its first delta and
    # `llm_stream_idle_s` between deltas.
    min_rerank_score_for_answer: float = 0.3

    # Auth. The default secret only exists so a fresh clone runs;
    # outside `environment = "development"` / "test" startup refuses it (see
    # `insecure_settings`). Tokens are short-lived on purpose: there is no
    # refresh flow, so a working day is the trade-off between convenience
    # and how long a leaked token stays usable.
    jwt_secret: str = "dev-only-insecure-secret-change-me"
    jwt_issuer: str = "normeon"
    jwt_ttl_minutes: int = 8 * 60
    # Passwords for the demo users `python -m app.db.seed` creates. The
    # readers (the guest and the second tenant's user) are public; the admin
    # can upload documents, so a public deployment sets her password to a
    # secret value.
    demo_admin_password: str = "normeon-demo"
    demo_reader_password: str = "normeon-demo"

    # Upload limits. A body over `max_upload_mb` is refused
    # before it is read; a file is opened and checked (encryption, page
    # count, zip-bomb shape) before anything is stored; parsing in the
    # background gives up after `parse_timeout_s`.
    max_upload_mb: int = 50
    # Where uploaded files are kept for the PDF viewer. Without a persistent
    # disk they are lost at restart; answers and the text view do not need them.
    document_storage_dir: Path = Path("data/documents")
    max_request_kb: int = 256  # every other endpoint takes small JSON

    # Per-IP rate limits (core/rate_limit.py); 0 turns a rule
    # off, the default for development and tests. The deployed image sets
    # them: a shared demo link must not spend the free-tier quota at once.
    rate_limit_login_per_minute: int = 0
    rate_limit_questions_per_minute: int = 0
    rate_limit_uploads_per_hour: int = 0
    # Questions answered per day across all tenants before the app stops
    # answering until midnight UTC (services/budget.py); None = no cap.
    daily_question_limit: int | None = None
    max_document_pages: int = 2000
    max_docx_uncompressed_mb: int = 200
    max_docx_compression_ratio: int = 100
    upload_check_timeout_s: float = 20.0
    parse_timeout_s: float = 300.0
    # OCR for scanned pages: a PDF page whose text layer has fewer than
    # `ocr_min_chars` characters is read with tesseract instead.
    ocr_enabled: bool = True
    ocr_language: str = "deu"
    ocr_dpi: int = 300
    ocr_min_chars: int = 50
    # Extraction check: a PDF whose chunks lose or make up more than this
    # share of the numbers in its text layer is flagged as incomplete in the
    # document list. Zero because a correct extraction differs by nothing:
    # with the line-join fix (#92), StVZO and FZV match on all 3,677 numbers.
    extraction_warning_share: float = 0.0

    # Observability. Traces: `console` logs one readable line per
    # request; `otlp` sends them to a collector at `otel_endpoint`.
    # `/metrics` is open when `metrics_token` is unset (a scraper on the
    # internal network); set it to require `Authorization: Bearer <token>`.
    otel_exporter: Literal["console", "otlp", "none"] = "console"
    otel_endpoint: str = "http://localhost:4318/v1/traces"
    metrics_token: str | None = None


settings = Settings()

_DEV_ENVIRONMENTS = frozenset({"development", "test"})


def insecure_settings(s: Settings) -> list[str]:
    """Settings that are fine on a laptop and dangerous anywhere else."""
    if s.environment in _DEV_ENVIRONMENTS:
        return []
    problems = []
    if s.jwt_secret == Settings.model_fields["jwt_secret"].default or len(s.jwt_secret) < 32:
        problems.append("JWT_SECRET must be set to a random value of at least 32 characters")
    return problems
