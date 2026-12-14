"""FastAPI route definitions for the epistemic verification pipeline.

Provides both sync (ThreadPoolExecutor) and async (native asyncio) pipeline paths.
The /api/pipeline uses the async path by default for both streaming and non-streaming.
The V2 endpoints are kept for backward compat.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import hmac
import ipaddress
import json
import logging
import os
import threading
import time
from collections import defaultdict
from urllib.parse import urlparse

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.routing import APIRoute

import config
from api.rate_limit import get_rate_limit_info, rate_limit_dependency
from api.ui import UI_HTML
from pipeline.feedback import FeedbackEntry, get_feedback_store
from pipeline.grounded_rag import (
    GroundedDocumentRequest,
    GroundedDocumentResponse,
    GroundedFolderSyncRequest,
    GroundedQueryRequest,
    GroundedRAGResponse,
    run_grounded_rag,
)
from pipeline.helpers import PipelineError
from pipeline.knowledge_store import KnowledgeStore, KnowledgeStoreError
from pipeline.metrics import get_aggregate
from pipeline.models import (
    FeedbackRequest,
    OpenAIConfig,
    PipelineRequest,
    PipelineResponse,
    StageConfig,
    StressRequest,
    TavilyConfig,
)
from pipeline.orchestrator import run_pipeline, run_pipeline_async
from pipeline.stress import generate_stress_results

router = APIRouter()
logger = logging.getLogger("api.routes")


# Allowed hostnames for custom provider endpoints.
# Uses strict hostname parsing to prevent SSRF via URL authority bypass
# (e.g. http://localhost:password@attacker.com would pass a prefix check
#  but route to attacker.com).
_ALLOWED_HOSTS: set[str] = {
    "openrouter.ai",
    "api.openai.com",
    "api.anthropic.com",
    "localhost",
    "127.0.0.1",
    "host.docker.internal",
}

# Hosts that should never allow subdomain matching.
# e.g. "evil.localhost" could resolve to an attacker-controlled IP.
_NO_SUBDOMAIN_HOSTS: set[str] = {"localhost", "127.0.0.1"}

# Allow extending via env var (comma-separated URLs or hostnames)
_extra = os.getenv("ALLOWED_BASE_URLS", "")
if _extra:
    for _p in _extra.split(","):
        _p = _p.strip()
        if not _p:
            continue
        try:
            _candidate = _p if "://" in _p else f"https://{_p}"
            _h = urlparse(_candidate).hostname
            if _h:
                _ALLOWED_HOSTS.add(_h.lower())
        except Exception:
            pass


def _validate_base_url(url: str):
    """Reject base_url values whose hostname is not in the allowlist.

    Uses proper URL parsing instead of string prefix matching to prevent
    SSRF via URL authority/userinfo bypass attacks.

    Additional hardening:
    - Subdomain matching is disabled for localhost/127.0.0.1 to prevent
      DNS rebinding via evil.localhost.
    - HTTPS is required for non-local hosts to prevent credential leakage.
    """
    try:
        parsed = urlparse(url.strip())
        hostname = (parsed.hostname or "").lower()
        scheme = (parsed.scheme or "").lower()

        if not hostname:
            raise ValueError("empty hostname")

        # Exact match always accepted
        if hostname in _ALLOWED_HOSTS:
            # Non-local hosts must use HTTPS
            if hostname not in _NO_SUBDOMAIN_HOSTS and hostname != "host.docker.internal":
                if scheme != "https":
                    raise HTTPException(
                        status_code=400,
                        detail=f"External base_url must use HTTPS (got {scheme}://).",
                    )
            return

        # Subdomain match (e.g. staging.api.openai.com → api.openai.com)
        # but NOT for localhost-class hosts (evil.localhost is dangerous)
        subdomain_hosts = _ALLOWED_HOSTS - _NO_SUBDOMAIN_HOSTS
        if any(hostname.endswith("." + h) for h in subdomain_hosts):
            if scheme != "https":
                raise HTTPException(
                    status_code=400,
                    detail=f"External base_url must use HTTPS (got {scheme}://).",
                )
            return

    except HTTPException:
        raise
    except Exception:
        pass

    raise HTTPException(
        status_code=400,
        detail=(
            f"base_url hostname not in allowlist. Allowed hosts: "
            f"{', '.join(sorted(list(_ALLOWED_HOSTS)[:6]))}... "
            f"Set ALLOWED_BASE_URLS env var to add custom hosts."
        ),
    )


# Request headers that only appear when a proxy, tunnel or CDN relayed the
# request. A relayed request reaches this process from the relay's address, so
# a loopback socket peer says nothing about where the caller really is.
_FORWARDING_HEADERS = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "via",
    "cf-connecting-ip",
    "true-client-ip",
)

_ADMIN_LOCAL_ONLY_DETAIL = (
    "Admin access refused: no ADMIN_TOKEN is set, so only direct requests from "
    "the machine running the service (http://localhost:<port>, no proxy) are "
    "accepted. Set the ADMIN_TOKEN environment variable and send "
    "'Authorization: Bearer <ADMIN_TOKEN>' to use this endpoint from elsewhere."
)


def _is_loopback_ip(host: str | None) -> bool:
    """Return True when *host* is a loopback IP literal (127.0.0.0/8 or ::1)."""
    try:
        address = ipaddress.ip_address((host or "").strip())
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    if mapped is not None:
        address = mapped
    return address.is_loopback


def _is_local_name(host: str | None) -> bool:
    """Return True for ``localhost`` or a loopback IP literal."""
    name = (host or "").strip().lower()
    return name == "localhost" or _is_loopback_ip(name)


def _is_direct_local_request(request: Request) -> bool:
    """Return True only for a request made on the machine running the service.

    The socket peer must be a loopback address. X-Forwarded-For is never used
    to *grant* this: any forwarding header means a proxy relayed the request,
    and then the peer address is the proxy's, not the caller's. The Host and
    Origin checks keep another site open in the operator's browser from
    reaching the loopback port (DNS rebinding, cross-site form posts).
    """
    client = request.client
    if client is None or not _is_loopback_ip(client.host):
        return False
    headers = request.headers
    if any(name in headers for name in _FORWARDING_HEADERS):
        return False
    try:
        host_name = urlparse("//" + headers.get("host", "")).hostname
    except ValueError:
        return False
    if not _is_local_name(host_name):
        return False
    origin = headers.get("origin")
    if origin is not None:
        try:
            origin_name = urlparse(origin).hostname
        except ValueError:
            return False
        if not _is_local_name(origin_name):
            return False
    return True


def _require_admin(request: Request):
    """Verify a control-plane token on config-mutation endpoints.

    ADMIN_TOKEN takes precedence. When grounded mode is enabled without a
    separate admin token, its mandatory knowledge token also closes the model
    configuration plane that determines where private evidence is sent.

    With no token configured the endpoints fail closed for everyone except a
    direct loopback caller, so local single-user development keeps working
    while a deployment that forgot ADMIN_TOKEN is not left open.
    """
    token = config.ADMIN_TOKEN or config.KNOWLEDGE_API_TOKEN
    if not token:
        if _is_direct_local_request(request):
            return
        raise HTTPException(status_code=403, detail=_ADMIN_LOCAL_ONLY_DETAIL)
    auth = request.headers.get("authorization", "")
    expected = f"Bearer {token}"
    if not hmac.compare_digest(auth.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail=(
                "Unauthorized — invalid or missing control-plane token. Send "
                "'Authorization: Bearer <ADMIN_TOKEN>' (or <KNOWLEDGE_API_TOKEN> "
                "when ADMIN_TOKEN is not set)."
            ),
        )


def _require_grounded_access(request: Request):
    """Protect all reads and writes to the private local knowledge corpus.

    Unlike the development-friendly admin endpoints, grounded endpoints remain
    disabled when no token is configured.  User data must never become a public
    endpoint because an environment variable was omitted.
    """
    token = config.KNOWLEDGE_API_TOKEN
    if not token:
        raise HTTPException(
            status_code=503,
            detail=(
                "Grounded knowledge endpoints are disabled until "
                "KNOWLEDGE_API_TOKEN is set."
            ),
        )
    supplied = request.headers.get("authorization", "")
    expected = f"Bearer {token}"
    if not hmac.compare_digest(supplied.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized — invalid or missing knowledge token.",
        )


# ---- UI ----

@router.get("/", response_class=HTMLResponse)
def ui():
    return UI_HTML


# ---- Health check (for Railway / load balancers) ----

@router.get("/health")
def health():
    from pipeline.nli import is_nli_available, NLI_SERVICE_URL
    return {
        "status": "ok",
        "key_set": config.has_api_key(),
        "tavily_enabled": config.is_tavily_enabled(),
        "nli_available": is_nli_available(),
        "nli_mode": "remote" if NLI_SERVICE_URL else ("local" if is_nli_available() else "disabled"),
    }


# ---- NLI status ----

@router.get("/api/nli/status")
def nli_status():
    """Return NLI verification layer availability and configuration."""
    from pipeline.nli import is_nli_available, NLI_SERVICE_URL, NLI_MODEL
    from pipeline.nli import ENTAILMENT_THRESHOLD, CONTRADICTION_THRESHOLD
    available = is_nli_available()
    return {
        "available": available,
        "mode": "remote" if NLI_SERVICE_URL else ("local" if available else "disabled"),
        "model": NLI_MODEL if available and not NLI_SERVICE_URL else None,
        "remote_url_set": bool(NLI_SERVICE_URL),
        "thresholds": {
            "entailment": ENTAILMENT_THRESHOLD,
            "contradiction": CONTRADICTION_THRESHOLD,
        },
    }


# ---- OpenAI config ----

@router.post("/api/openai/config", dependencies=[Depends(_require_admin)])
def set_openai_config(cfg: OpenAIConfig):
    clean_key = cfg.api_key.strip()
    clean_key = clean_key.encode("ascii", errors="ignore").decode("ascii")
    clean_key = clean_key.replace(" ", "")
    if not clean_key:
        raise HTTPException(status_code=400, detail="Invalid API key.")
    config.set_runtime_config(clean_key, cfg.model)
    return {"status": "ok", "model": cfg.model, "key_set": True}


@router.get("/api/openai/config")
def get_openai_config():
    # Public route: report only whether a key is set, never any of its
    # characters (a prefix or suffix narrows the key and identifies it).
    if not config.has_api_key():
        return {"key_set": False}
    return {"key_set": True, "model": config.get_model()}


# ---- Tavily (web search) config ----

@router.post("/api/tavily/config", dependencies=[Depends(_require_admin)])
def set_tavily_config(cfg: TavilyConfig):
    clean_key = cfg.api_key.strip()
    clean_key = clean_key.encode("ascii", errors="ignore").decode("ascii")
    clean_key = clean_key.replace(" ", "")
    if not clean_key:
        raise HTTPException(status_code=400, detail="Invalid Tavily API key.")
    config.set_tavily_config(clean_key, cfg.enabled)
    return {"status": "ok", "enabled": cfg.enabled, "key_set": True}


@router.get("/api/tavily/config")
def get_tavily_config():
    # Public route: no key characters, as for /api/openai/config.
    if not config.has_tavily_key():
        return {"key_set": False, "enabled": False}
    return {"key_set": True, "enabled": config.is_tavily_enabled()}


@router.post("/api/tavily/toggle", dependencies=[Depends(_require_admin)])
def toggle_tavily(enabled: bool = True):
    if not config.has_tavily_key():
        raise HTTPException(status_code=400, detail="Set Tavily API key first.")
    config.set_tavily_enabled(enabled)
    return {"status": "ok", "enabled": enabled}


# ---- Per-stage model config ----

@router.post("/api/stage/config", dependencies=[Depends(_require_admin)])
def set_stage_config_endpoint(cfg: StageConfig):
    clean_key = cfg.api_key.strip().encode("ascii", errors="ignore").decode("ascii").replace(" ", "")
    # Validate base_url against allowlist to prevent SSRF
    if cfg.base_url:
        _validate_base_url(cfg.base_url)
    try:
        config.set_stage_config(cfg.stage, cfg.provider, clean_key, cfg.model, cfg.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "stage": cfg.stage, "provider": cfg.provider}


@router.get("/api/stage/config/{stage}")
def get_stage_config_endpoint(stage: str):
    if stage not in config.VALID_STAGES:
        raise HTTPException(status_code=404, detail=f"Unknown stage: {stage}")
    cfg = config.get_stage_config(stage)
    return {
        "stage": stage,
        "provider": cfg["provider"],
        "model": cfg["model"],
        "key_set": bool(cfg["api_key"]),
    }


# ---- Metrics ----

@router.get("/api/metrics")
def metrics_endpoint():
    """Return aggregate pipeline metrics since startup."""
    return get_aggregate().to_dict()


# ---- Feedback ----

@router.post("/api/feedback")
def submit_feedback(req: FeedbackRequest):
    """Submit user feedback on a pipeline result."""
    if req.rating not in ("accurate", "inaccurate", "partially_accurate"):
        raise HTTPException(status_code=400, detail="Rating must be: accurate, inaccurate, or partially_accurate")
    import uuid
    store = get_feedback_store()
    entry = FeedbackEntry(
        feedback_id=uuid.uuid4().hex[:12],
        request_id=req.request_id,
        prompt=req.prompt,
        rating=req.rating,
        verdict_correct=req.verdict_correct,
        confidence_correct=req.confidence_correct,
        comment=req.comment,
    )
    store.add(entry)
    return {"status": "ok", "feedback_id": entry.feedback_id}


@router.get("/api/feedback/summary")
def feedback_summary():
    """Return aggregate feedback statistics."""
    return get_feedback_store().get_summary()


# ---- Pipeline ----

# Server-side timeout (seconds) — must finish before the CDN/proxy timeout
# to return a proper JSON error instead of the platform's XML/HTML error page.
# Default 90 s accommodates arbiter + rewrite loops without false timeouts.
_PIPELINE_TIMEOUT = int(os.getenv("PIPELINE_TIMEOUT", "90"))
# 8 workers: allows concurrent pipelines without exhausting Railway CPU budget.
_executor = concurrent.futures.ThreadPoolExecutor(max_workers=8)


class _PipelineCancelled(Exception):
    """Raised inside a sync pipeline thread once nobody waits for its result."""


def _cancellable_emit(cancelled: threading.Event, emit=None):
    """Wrap a sync-pipeline ``emit`` callback so it can stop the pipeline.

    A worker thread cannot be killed, but ``run_pipeline`` calls ``emit`` at
    every stage boundary before the next LLM call. Once *cancelled* is set
    (request timed out or the client went away), the next call raises and the
    thread stops instead of paying for the remaining stages.
    """
    def _emit(event: dict):
        if cancelled.is_set():
            raise _PipelineCancelled("pipeline request was abandoned")
        if emit is not None:
            emit(event)

    return _emit

def _stream_pipeline(req: PipelineRequest):
    """Sync streaming fallback — used by V2 endpoints.

    Uses a thread-safe queue to receive real stage_start / stage_complete
    events emitted by the orchestrator's ``emit`` callback.
    """
    import queue

    event_q: queue.Queue = queue.Queue()
    result_holder: list = []
    error_holder: list = []
    start = time.monotonic()
    cancelled = threading.Event()

    def _emit(event: dict):
        """Callback passed to run_pipeline for real stage events."""
        event["elapsed"] = round(time.monotonic() - start, 1)
        event_q.put(event)

    def _run():
        try:
            result = run_pipeline(req, emit=_cancellable_emit(cancelled, _emit))
            result_holder.append(result)
        except Exception as e:
            error_holder.append(e)
        finally:
            event_q.put(None)  # sentinel: pipeline finished

    t = threading.Thread(target=_run, daemon=True)
    t.start()

    # Drain events until pipeline completes (sentinel = None)
    timeout = _PIPELINE_TIMEOUT
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                yield json.dumps({"type": "error", "detail": f"Pipeline timed out after {timeout}s.", "status_code": 504}) + "\n"
                return
            try:
                event = event_q.get(timeout=min(remaining, 1.0))
            except queue.Empty:
                continue
            if event is None:
                break  # pipeline done
            yield json.dumps(event) + "\n"
    finally:
        # Timed out or client gone: stop the worker at its next stage boundary.
        cancelled.set()

    # Emit final result or error
    if error_holder:
        e = error_holder[0]
        if isinstance(e, PipelineError):
            yield json.dumps({"type": "error", "detail": e.detail, "status_code": e.status_code}) + "\n"
        else:
            # Not inside an except block: pass the stored error explicitly,
            # or the log would carry no traceback ("NoneType: None").
            logger.error("Unhandled error in sync streaming pipeline", exc_info=e)
            yield json.dumps({"type": "error", "detail": "Internal server error", "status_code": 500}) + "\n"
    elif result_holder:
        yield json.dumps({"type": "result", "data": result_holder[0].model_dump()}) + "\n"


async def _stream_pipeline_async(req: PipelineRequest):
    """Native async event streaming — uses run_pipeline_async without blocking threads.

    Uses an asyncio.Queue to receive stage events from the emit callback.
    The emit callback is called from within the async pipeline coroutine
    (same event loop), so put_nowait is safe.
    """
    event_q: asyncio.Queue = asyncio.Queue()
    start = time.monotonic()

    def _emit(event: dict):
        """Callback passed to run_pipeline_async for real stage events."""
        event["elapsed"] = round(time.monotonic() - start, 1)
        event_q.put_nowait(event)

    # Launch the async pipeline as a concurrent task
    pipeline_task = asyncio.create_task(run_pipeline_async(req, emit=_emit))

    try:
        deadline = time.monotonic() + _PIPELINE_TIMEOUT
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                pipeline_task.cancel()
                yield json.dumps({"type": "error", "detail": f"Pipeline timed out after {_PIPELINE_TIMEOUT}s.", "status_code": 504}) + "\n"
                return

            try:
                event = await asyncio.wait_for(event_q.get(), timeout=min(remaining, 0.5))
                yield json.dumps(event) + "\n"
            except asyncio.TimeoutError:
                # No event within 0.5s — check if pipeline finished
                if pipeline_task.done():
                    # Drain remaining events
                    while not event_q.empty():
                        yield json.dumps(event_q.get_nowait()) + "\n"
                    break

        # Yield the final result or error
        try:
            result = await pipeline_task
            yield json.dumps({"type": "result", "data": result.model_dump()}) + "\n"
        except PipelineError as e:
            yield json.dumps({"type": "error", "detail": e.detail, "status_code": e.status_code}) + "\n"
        except Exception:
            logger.exception("Unhandled error in async streaming pipeline")
            yield json.dumps({"type": "error", "detail": "Internal server error", "status_code": 500}) + "\n"
    finally:
        if not pipeline_task.done():
            pipeline_task.cancel()
        try:
            await pipeline_task
        except (asyncio.CancelledError, Exception):
            pass


@router.post("/api/pipeline", response_model=PipelineResponse, dependencies=[Depends(rate_limit_dependency)])
async def pipeline_endpoint(req: PipelineRequest, request: Request):
    """Main pipeline endpoint — uses native async I/O (V4).

    Both streaming and non-streaming modes use the async pipeline,
    avoiding ThreadPoolExecutor entirely. A timeout cancels the pipeline
    task. There is no sync fallback: a failed async run may already have
    paid for LLM calls, and rerunning the whole pipeline would pay again.
    """
    # Native async streaming — uses asyncio.Queue, no OS threads
    if getattr(req, "stream", False):
        return StreamingResponse(
            _stream_pipeline_async(req),
            media_type="application/x-ndjson",
        )

    # Native async path — no ThreadPoolExecutor, no thread locks
    try:
        result = await asyncio.wait_for(
            run_pipeline_async(req),
            timeout=_PIPELINE_TIMEOUT,
        )
        return result
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline timed out after {_PIPELINE_TIMEOUT}s. Try a simpler query or disable web search.",
        )
    except PipelineError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    except Exception:
        logger.exception("Async pipeline failed unexpectedly")
        raise HTTPException(status_code=500, detail="Internal server error")


@router.post(
    "/api/grounded/documents/{document_id}",
    response_model=GroundedDocumentResponse,
    dependencies=[Depends(rate_limit_dependency), Depends(_require_grounded_access)],
)
async def grounded_document_upsert(document_id: str, req: GroundedDocumentRequest):
    """Store an immutable document version and atomically update the FTS index."""
    store = KnowledgeStore(config.KNOWLEDGE_ROOT)
    try:
        record = await asyncio.to_thread(
            store.upsert_document,
            document_id,
            req.folder,
            req.title,
            req.content,
            expected_revision_id=req.expected_revision_id,
            revision_reason=req.revision_reason,
        )
        return GroundedDocumentResponse.from_record(record)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KnowledgeStoreError as exc:
        raise HTTPException(status_code=409, detail=str(exc))


@router.get(
    "/api/grounded/documents",
    response_model=list[GroundedDocumentResponse],
    dependencies=[Depends(rate_limit_dependency), Depends(_require_grounded_access)],
)
async def grounded_documents_list(folder: str | None = None):
    """List active documents in the grounded knowledge store."""
    store = KnowledgeStore(config.KNOWLEDGE_ROOT)
    records = await asyncio.to_thread(store.list_documents, folder=folder)
    return [GroundedDocumentResponse.from_record(r) for r in records]


@router.get(
    "/api/grounded/receipts/{run_id}",
    dependencies=[Depends(rate_limit_dependency), Depends(_require_grounded_access)],
)
async def grounded_receipt_get(run_id: str):
    """Retrieve an immutable cryptographic run receipt for an earlier grounded query."""
    store = KnowledgeStore(config.KNOWLEDGE_ROOT)
    try:
        receipt = await asyncio.to_thread(store.load_run_receipt, run_id)
        return receipt
    except KnowledgeStoreError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


class _FolderSyncRequest(GroundedFolderSyncRequest):
    """Folder sync body; ``prune`` also retires documents whose file is gone."""

    prune: bool = False


@router.post(
    "/api/grounded/sync-folder",
    response_model=list[GroundedDocumentResponse],
    dependencies=[Depends(rate_limit_dependency), Depends(_require_grounded_access)],
)
async def grounded_folder_sync(req: _FolderSyncRequest):
    """Ingest a directory of documents into the grounded knowledge store.

    The caller only names a folder. Which part of the server filesystem may be
    read at all is the operator's decision (KNOWLEDGE_INGEST_ROOT); without it
    the route stays disabled, so a token holder can never pick arbitrary
    server directories. The store resolves symlinks and ``..`` before it
    checks that the folder, and every file in it, is inside that root.

    Re-syncing updates edited files. With ``"prune": true`` documents under
    ``target_folder`` whose file is gone are retired from the corpus too; the
    response lists the documents that are active after the sync.
    """
    store = KnowledgeStore(config.KNOWLEDGE_ROOT)
    try:
        ingest_root = store.allowed_root
    except (OSError, RuntimeError):
        ingest_root = None
    if ingest_root is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "Folder sync is disabled until KNOWLEDGE_INGEST_ROOT is set to "
                "the server directory that may be ingested."
            ),
        )
    try:
        records = await asyncio.to_thread(
            store.sync_folder,
            req.folder_path,
            target_folder=req.target_folder,
            allowed_root=ingest_root,
            prune=req.prune,
        )
        return [GroundedDocumentResponse.from_record(r) for r in records]
    except (KnowledgeStoreError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.post(
    "/api/grounded/query",
    response_model=GroundedRAGResponse,
    dependencies=[Depends(rate_limit_dependency), Depends(_require_grounded_access)],
)
async def grounded_query(req: GroundedQueryRequest):
    """Answer from the fixed local corpus through all grounded evidence gates."""
    try:
        return await asyncio.wait_for(run_grounded_rag(req), timeout=_PIPELINE_TIMEOUT)
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Grounded pipeline timed out after {_PIPELINE_TIMEOUT}s.",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except KnowledgeStoreError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    except PipelineError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/v2/pipeline", response_model=PipelineResponse, dependencies=[Depends(rate_limit_dependency)])
async def v2_pipeline_endpoint(req: PipelineRequest, request: Request):
    """V2 pipeline endpoint with true stage streaming and verdict labels.

    Returns:
    - JSON (non-stream): full PipelineResponse with ``verdict_label`` field.
    - NDJSON (stream=true): real stage events emitted from the orchestrator.
    """
    if getattr(req, "stream", False):
        return StreamingResponse(
            _stream_pipeline(req),
            media_type="application/x-ndjson",
        )

    loop = asyncio.get_running_loop()
    cancelled = threading.Event()
    try:
        result = await asyncio.wait_for(
            loop.run_in_executor(_executor, run_pipeline, req, _cancellable_emit(cancelled)),
            timeout=_PIPELINE_TIMEOUT,
        )
        return result
    except asyncio.TimeoutError:
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline timed out after {_PIPELINE_TIMEOUT}s. Try a simpler query or disable web search.",
        )
    except PipelineError as e:
        raise HTTPException(status_code=e.status_code, detail=e.detail)
    finally:
        # The worker thread cannot be killed; after a timeout or a client
        # disconnect it stops at its next stage boundary instead of finishing.
        cancelled.set()


# ---- V2 admin config (requires auth) ----

@router.post("/v2/admin/config", dependencies=[Depends(_require_admin)])
def v2_admin_config(cfg: StageConfig):
    """Admin-only configuration endpoint (v2).

    Identical behavior to /api/stage/config but namespaced under /v2/admin.
    """
    clean_key = cfg.api_key.strip().encode("ascii", errors="ignore").decode("ascii").replace(" ", "")
    if cfg.base_url:
        _validate_base_url(cfg.base_url)
    try:
        config.set_stage_config(cfg.stage, cfg.provider, clean_key, cfg.model, cfg.base_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"status": "ok", "stage": cfg.stage, "provider": cfg.provider}


@router.get("/v2/public/capabilities")
def v2_public_capabilities():
    """Public endpoint: available providers, NLI status (no secrets)."""
    from pipeline.nli import is_nli_available, NLI_SERVICE_URL
    return {
        "providers": sorted(config.PROVIDERS),
        "stages": ["gpt1", "gpt2", "gpt3"],
        "tiers": ["strict", "standard", "light"],
        "output_formats": ["auto", "structured", "annotated", "concise"],
        "nli_available": is_nli_available(),
        "nli_mode": "remote" if NLI_SERVICE_URL else ("local" if is_nli_available() else "disabled"),
        "tavily_enabled": config.is_tavily_enabled(),
        "max_prompt_length": config.MAX_PROMPT_LENGTH,
    }


@router.get("/api/rate-limit")
def rate_limit_info(request: Request):
    """Return current rate limit usage for the caller's IP."""
    return get_rate_limit_info(request)


# ---- Stress test ----

# A stress request is a handful of small fields; anything bigger is refused
# before it is buffered.
_STRESS_MAX_BODY_BYTES = 4_096


class _CappedBodyRoute(APIRoute):
    """APIRoute that refuses request bodies larger than ``max_body_bytes``.

    FastAPI buffers the whole body before dependencies run, so the cap wraps
    the ASGI receive channel itself (declared Content-Length and streamed
    chunks alike). This works on every FastAPI version requirements.txt allows.
    """

    max_body_bytes = _STRESS_MAX_BODY_BYTES

    def get_route_handler(self):
        handler = super().get_route_handler()
        limit = self.max_body_bytes

        async def capped_handler(request: Request):
            too_large = HTTPException(
                status_code=413,
                detail=f"Request body too large (limit {limit} bytes).",
            )
            declared = request.headers.get("content-length", "").strip()
            if declared.isdigit() and int(declared) > limit:
                raise too_large
            received = 0
            receive = request.receive

            async def limited_receive():
                nonlocal received
                message = await receive()
                if message.get("type") == "http.request":
                    received += len(message.get("body", b""))
                    if received > limit:
                        raise too_large
                return message

            return await handler(Request(request.scope, limited_receive))

        return capped_handler


def stress_endpoint(req: StressRequest):
    """Run stress harness inline -- returns streaming NDJSON progress + final score.

    Each call can start up to 100 full pipelines, so it needs the same operator
    access as the config routes (ADMIN_TOKEN, or a direct local request when no
    token is set). The operator check runs before the rate limiter so refused
    callers cannot use up the operator's quota.
    """
    if not config.has_api_key():
        raise HTTPException(status_code=400, detail="Set your OpenAI API key first.")

    # Load tests
    tests_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests.json")
    if not os.path.exists(tests_path):
        raise HTTPException(status_code=404, detail="tests.json not found")

    with open(tests_path, "r", encoding="utf-8") as f:
        tests = json.load(f)

    if req.category:
        tests = [t for t in tests if t["category"] == req.category]

    if req.count:
        by_cat = defaultdict(list)
        for t in tests:
            by_cat[t["category"]].append(t)
        tests = []
        for cat in sorted(by_cat):
            tests.extend(by_cat[cat][:req.count])

    if not tests:
        raise HTTPException(status_code=400, detail="No matching test cases.")

    tier = getattr(req, "tier", "strict") or "strict"
    start_index = getattr(req, "start_index", 0) or 0

    return StreamingResponse(
        generate_stress_results(tests, tier=tier, start_index=start_index),
        media_type="application/x-ndjson",
    )


router.add_api_route(
    "/api/stress",
    stress_endpoint,
    methods=["POST"],
    dependencies=[Depends(_require_admin), Depends(rate_limit_dependency)],
    route_class_override=_CappedBodyRoute,
)
