import asyncio
import contextlib
import hashlib
import tempfile
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any
from uuid import UUID

import structlog
from sqlalchemy import select, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.adapters.embedding.base import EmbeddingAdapter
from app.adapters.ocr.tesseract import default_ocr
from app.adapters.parsing.docx import parse_docx
from app.adapters.parsing.pdf import parse_pdf
from app.adapters.storage.base import DocumentStorage
from app.adapters.storage.local import default_storage
from app.core.config import settings
from app.core.observability import phase
from app.db.models import Chunk, Document, Embedding
from app.domain.chunking import ALL_STRATEGIES
from app.domain.chunking import Chunk as DomainChunk
from app.domain.extraction_check import check_numbers
from app.domain.normalization import normalize_de
from app.domain.parsing import ParsedDocument

EMBEDDING_BATCH_SIZE = 32

# Dispatch by file extension -- both parsers produce the same ParsedDocument
# shape, so everything downstream (chunking, embedding) is format-agnostic.
def _parse_pdf_with_ocr(path: Path) -> ParsedDocument:
    # Scanned pages are read by OCR when tesseract is available.
    return parse_pdf(path, ocr=default_ocr(), ocr_min_chars=settings.ocr_min_chars)


_PARSERS: dict[str, Callable[[Path], ParsedDocument]] = {
    ".pdf": _parse_pdf_with_ocr,
    ".docx": parse_docx,
}
SUPPORTED_SUFFIXES = frozenset(_PARSERS)

_log = structlog.get_logger(__name__)


def document_file_key(document: Document) -> str:
    """Where the original of a document is stored. Built from values the
    server computed, never from the uploaded name, apart from a known suffix."""
    suffix = Path(document.filename).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"unsupported file type: {suffix!r}")
    return f"{document.tenant_id}/{document.content_hash}{suffix}"


async def store_document_file(
    storage: DocumentStorage, document: Document, content: bytes
) -> None:
    """Keeps the original for the PDF viewer. A failure is logged and goes no
    further: answers and the text view work without the file."""
    try:
        await asyncio.to_thread(storage.save, document_file_key(document), content)
    except OSError:
        _log.exception("ingestion.file_not_stored", document_id=str(document.id))


async def get_or_create_document(
    session: AsyncSession,
    tenant_id: UUID,
    filename: str,
    doc_type: str,
    content: bytes,
    *,
    version_label: str | None = None,
    valid_from: date | None = None,
    valid_until: date | None = None,
) -> tuple[Document, bool]:
    """Fast, synchronous half of ingestion: hash the upload and look up (or
    create) its Document row. Returns (document, created) so a caller (the
    upload endpoint) can respond immediately and decide from `created` and
    the existing row's `status` whether the slow parse/chunk/embed work
    (`process_document`) still needs scheduling -- an identical file that
    is already being processed must not be processed a second time in
    parallel.

    `version_label`/`valid_from`/`valid_until` are needed for version-
    conflict detection (`find_version_conflicts` groups by
    `version_label`). An existing document keeps the values it was first
    created with."""
    content_hash = hashlib.sha256(content).hexdigest()

    existing = await session.scalar(
        select(Document).where(
            Document.tenant_id == tenant_id, Document.content_hash == content_hash
        )
    )
    if existing is not None:
        return existing, False

    document = Document(
        tenant_id=tenant_id,
        content_hash=content_hash,
        filename=filename,
        doc_type=doc_type,
        version_label=version_label,
        valid_from=valid_from,
        valid_until=valid_until,
        status="pending",
    )
    session.add(document)
    try:
        await session.commit()
    except IntegrityError:
        # Two uploads of the same new file raced past the lookup above and
        # the other one inserted first (uq_doc_tenant_hash): that document
        # is this one.
        await session.rollback()
        raced = await session.scalar(
            select(Document).where(
                Document.tenant_id == tenant_id, Document.content_hash == content_hash
            )
        )
        if raced is None:
            raise
        return raced, False
    await session.refresh(document)
    return document, True


async def process_document(
    session: AsyncSession, embedder: EmbeddingAdapter, document: Document, content: bytes
) -> None:
    """The slow half: parse -> chunk (both strategies) -> embed every chunk
    that has no embedding yet for this model. Safe to call repeatedly on the
    same document: a `ready` document is a no-op, and one stuck mid-pipeline
    (pending/parsing/embedding/failed) resumes rather than restarting, since
    chunk_hash / (chunk_id, model) uniqueness makes re-inserting an
    already-inserted chunk or embedding a no-op, and embedding is driven off
    "chunks still missing an embedding" rather than "chunks inserted this
    run" -- so a document interrupted partway through embedding finishes its
    remaining chunks instead of being marked ready with gaps.

    Status transitions each commit on their own, rather than the whole run
    being one transaction, so GET /documents/{id} can observe live progress
    while a large document is still being embedded.

    A failure records why (`error_code`): `parse_timeout` when
    parsing takes longer than `settings.parse_timeout_s`, `parse_failed`
    or `embedding_failed` otherwise. The parser runs in a worker thread,
    which cannot be killed: on a timeout the document is marked failed at
    once, and the thread finishes in the background."""
    if document.status == "ready":
        return

    error_code = "parse_failed"
    try:
        document.status = "parsing"
        document.error_code = None
        await session.commit()

        suffix = Path(document.filename).suffix.lower()
        parser = _PARSERS.get(suffix)
        if parser is None:
            raise ValueError(f"unsupported file type: {suffix!r}")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(content)
            tmp_path = Path(tmp.name)
        try:
            with phase("parse", suffix=suffix):
                parsed = await asyncio.wait_for(
                    asyncio.to_thread(parser, tmp_path), settings.parse_timeout_s
                )
        except TimeoutError:
            error_code = "parse_timeout"
            raise
        finally:
            # After a timeout the parser may still hold the file open,
            # which Windows refuses to delete; the OS temp dir cleans up.
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        document.page_count = max((b.page for b in parsed.blocks), default=0)

        chunked = {strategy.name: strategy.chunk(parsed) for strategy in ALL_STRATEGIES}
        for strategy_name, domain_chunks in chunked.items():
            await _insert_chunks(session, document, strategy_name, domain_chunks, parsed.ocr_pages)
        document.extraction_check = extraction_check(parsed, chunked)

        document.status = "embedding"
        error_code = "embedding_failed"
        await session.commit()

        pending = await _chunks_missing_embeddings(session, document, embedder.name)
        with phase("embed", chunks=len(pending), model=embedder.name):
            await _embed_and_store(session, embedder, pending)

        document.status = "ready"
        await session.commit()
        _log.info(
            "ingestion.ready",
            document_id=str(document.id),
            pages=document.page_count,
            ocr_pages=len(parsed.ocr_pages),
            embedded=len(pending),
            numbers_differing=_most_differing(document.extraction_check),
        )
    except Exception:
        _log.exception(
            "ingestion.failed",
            document_id=str(document.id),
            filename=document.filename,
            error_code=error_code,
        )
        document.status = "failed"
        document.error_code = error_code
        await session.commit()
        raise


async def ingest_document(
    session: AsyncSession,
    embedder: EmbeddingAdapter,
    tenant_id: UUID,
    filename: str,
    doc_type: str,
    content: bytes,
    *,
    version_label: str | None = None,
    valid_from: date | None = None,
    valid_until: date | None = None,
) -> tuple[Document, bool]:
    """Convenience wrapper running both halves in sequence -- used by the
    corpus-loading script and tests, which don't need the HTTP split between
    an immediate response and background processing."""
    document, _ = await get_or_create_document(
        session,
        tenant_id,
        filename,
        doc_type,
        content,
        version_label=version_label,
        valid_from=valid_from,
        valid_until=valid_until,
    )
    # Before the check below, so re-running the corpus script also stores the
    # originals of documents ingested before files were kept.
    await store_document_file(default_storage(), document, content)
    if document.status == "ready":
        return document, True
    await process_document(session, embedder, document, content)
    return document, False


def extraction_check(
    parsed: ParsedDocument, chunked: dict[str, list[DomainChunk]]
) -> dict[str, Any] | None:
    """Numbers of the text layer each strategy's chunks lost or made up.
    None without a text layer to compare with (DOCX)."""
    if parsed.reference_text is None:
        return None
    reference = parsed.reference_text
    checks = {
        name: check_numbers(reference, (c.content for c in chunks))
        for name, chunks in chunked.items()
    }
    return {
        "reference_numbers": max((c.reference_count for c in checks.values()), default=0),
        # Scanned pages have no text layer: what OCR read there is not checked.
        "unchecked_pages": sorted(parsed.ocr_pages),
        "strategies": {name: check.to_json() for name, check in checks.items()},
    }


def extraction_incomplete(check: dict[str, Any], warning_share: float) -> bool:
    """True when a strategy's chunks lose or make up more numbers than
    `warning_share` of the text layer's numbers."""
    allowed = warning_share * check["reference_numbers"]
    return any(
        s["missing_count"] + s["added_count"] > allowed for s in check["strategies"].values()
    )


def _most_differing(check: dict[str, Any] | None) -> int | None:
    if check is None:
        return None
    return max(
        (s["missing_count"] + s["added_count"] for s in check["strategies"].values()), default=0
    )


def region_rows(dc: DomainChunk) -> list[dict[str, Any]]:
    return [{"page": r.page, "bbox": list(r.bbox)} for r in dc.regions]


def _chunk_row(
    document: Document, strategy_name: str, dc: DomainChunk, ocr_pages: frozenset[int]
) -> dict[str, Any]:
    return {
        "document_id": document.id,
        "tenant_id": document.tenant_id,
        "strategy": strategy_name,
        "chunk_hash": hashlib.sha256(dc.content.encode("utf-8")).hexdigest(),
        "ordinal": dc.ordinal,
        "page_from": dc.page_from,
        "page_to": dc.page_to,
        "section_path": dc.section_path,
        "heading": dc.heading,
        # Placeholder span (the chunk's own content, start to end). The PDF
        # viewer draws `regions` instead, so no offset is needed.
        "char_start": 0,
        "char_end": len(dc.content),
        "content": dc.content,
        # Feeds the `tsv` generated column (to_tsvector('german', ...)).
        # Same function normalises the query side, so the two agree.
        "content_norm": normalize_de(dc.content),
        "token_count": dc.token_count,
        # Any of its pages read by OCR: the text may hold recognition errors.
        "ocr": any(page in ocr_pages for page in range(dc.page_from, dc.page_to + 1)),
        # DOCX has no pages to draw on, so only a PDF keeps positions.
        "regions": region_rows(dc) if document.filename.lower().endswith(".pdf") else None,
    }


async def _insert_chunks(
    session: AsyncSession,
    document: Document,
    strategy_name: str,
    domain_chunks: list[DomainChunk],
    ocr_pages: frozenset[int] = frozenset(),
) -> None:
    if not domain_chunks:
        return

    rows = [_chunk_row(document, strategy_name, dc, ocr_pages) for dc in domain_chunks]
    stmt = pg_insert(Chunk).values(rows).on_conflict_do_nothing(
        index_elements=["document_id", "strategy", "chunk_hash"]
    )
    await session.execute(stmt)

    # Resolve parent_ordinal -> parent_id now that every chunk of this
    # strategy has a real id -- including ones inserted in an earlier,
    # resumed attempt, not just the ones just inserted above.
    all_rows = await session.scalars(
        select(Chunk).where(Chunk.document_id == document.id, Chunk.strategy == strategy_name)
    )
    id_by_ordinal = {c.ordinal: c.id for c in all_rows}
    dc_by_ordinal = {dc.ordinal: dc for dc in domain_chunks}
    for ordinal, chunk_id in id_by_ordinal.items():
        dc = dc_by_ordinal.get(ordinal)
        if dc is None or dc.parent_ordinal is None:
            continue
        parent_id = id_by_ordinal.get(dc.parent_ordinal)
        if parent_id is not None:
            await session.execute(
                update(Chunk).where(Chunk.id == chunk_id).values(parent_id=parent_id)
            )
    await session.commit()


async def _chunks_missing_embeddings(
    session: AsyncSession, document: Document, model: str
) -> list[Chunk]:
    """Every chunk of this document without an embedding row for `model`,
    ordered so batching is deterministic. On a fresh document this is all of
    its chunks; on a resumed one it is only the chunks not yet embedded."""
    result = await session.scalars(
        select(Chunk)
        .outerjoin(Embedding, (Embedding.chunk_id == Chunk.id) & (Embedding.model == model))
        .where(Chunk.document_id == document.id, Embedding.chunk_id.is_(None))
        .order_by(Chunk.strategy, Chunk.ordinal)
    )
    return list(result)


async def _embed_and_store(
    session: AsyncSession, embedder: EmbeddingAdapter, chunks: list[Chunk]
) -> None:
    for start in range(0, len(chunks), EMBEDDING_BATCH_SIZE):
        batch = chunks[start : start + EMBEDDING_BATCH_SIZE]
        vectors = await asyncio.to_thread(embedder.embed_passages, [c.content for c in batch])
        stmt = (
            pg_insert(Embedding)
            .values(
                [
                    {
                        "chunk_id": chunk.id,
                        "model": embedder.name,
                        "dim": embedder.dim,
                        "vec": vector,
                    }
                    for chunk, vector in zip(batch, vectors, strict=True)
                ]
            )
            .on_conflict_do_nothing(index_elements=["chunk_id", "model"])
        )
        await session.execute(stmt)
        await session.commit()
