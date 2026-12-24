import asyncio
from collections import OrderedDict
import json
import logging
import sys
from urllib.parse import quote

import httpx
import setproctitle
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

try:
    import orjson as _fast_json
except ImportError:
    _fast_json = None

from miles.router.config import MilesRouterConfig
from miles.utils.logging_utils import configure_logger_raw
from miles.utils.workers.argv_utils import parse_config_argv

logger = logging.getLogger(__name__)

_PREFIX_BLOCK_SIZE = 128
_PREFIX_TEXT_BLOCK_CHARS = 512
_PREFIX_RECORD_STRIDE = 8
_PREFIX_MAX_ENTRIES = 200_000
_PREFIX_MAX_WORKERS_PER_BLOCK = 64


def compute_prefix_hashes(
    body: bytes,
    *,
    block_size: int = _PREFIX_BLOCK_SIZE,
    text_block_chars: int = _PREFIX_TEXT_BLOCK_CHARS,
) -> list[int] | None:
    """Compute cumulative block hashes for the prompt in a /generate JSON body."""
    try:
        payload = _fast_json.loads(body) if _fast_json is not None else json.loads(body)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None

    input_ids = payload.get("input_ids")
    if isinstance(input_ids, list) and input_ids and isinstance(input_ids[0], int):
        n = len(input_ids)
        if n < block_size:
            return [hash(("ids_short", tuple(input_ids)))]
        hashes: list[int] = []
        h = 0
        limit = (n // block_size) * block_size
        for start in range(0, limit, block_size):
            h = hash((h, tuple(input_ids[start : start + block_size])))
            hashes.append(h)
        return hashes

    text = payload.get("text")
    if isinstance(text, str) and text:
        n = len(text)
        if n < text_block_chars:
            return [hash(("text_short", text))]
        hashes = []
        h = 0
        limit = (n // text_block_chars) * text_block_chars
        for start in range(0, limit, text_block_chars):
            h = hash((h, text[start : start + text_block_chars]))
            hashes.append(h)
        return hashes

    return None


class _PrefixAffinityCache:
    """Bounded LRU map from cumulative prompt-block hash -> MRU worker URLs."""

    def __init__(
        self,
        *,
        max_entries: int = _PREFIX_MAX_ENTRIES,
        max_workers_per_block: int = _PREFIX_MAX_WORKERS_PER_BLOCK,
        record_stride: int = _PREFIX_RECORD_STRIDE,
    ) -> None:
        self.max_entries = max_entries
        self.max_workers_per_block = max_workers_per_block
        self.record_stride = record_stride
        self._entries: OrderedDict[int, OrderedDict[str, None]] = OrderedDict()

    def match_worker(
        self,
        hashes: list[int],
        worker_loads: dict[str, int],
        dead_workers: set[str],
        *,
        min_load: int,
        abs_threshold: int,
        rel_threshold: float,
    ) -> str | None:
        """Return the least-loaded eligible worker matching the deepest cached prefix block."""
        rel_limit = min_load * rel_threshold
        for h in reversed(hashes):
            workers = self._entries.get(h)
            if workers is None:
                continue
            best_worker: str | None = None
            best_load: int | None = None
            for w in workers:
                load = worker_loads.get(w)
                if load is None or w in dead_workers:
                    continue
                if (load - min_load) > abs_threshold and load > rel_limit:
                    continue
                if best_load is None or load < best_load:
                    best_worker = w
                    best_load = load
            if best_worker is not None:
                self._entries.move_to_end(h)
                return best_worker
        return None

    def record(self, hashes: list[int], worker_url: str) -> None:
        """Index block 0, strided checkpoints, and the endpoint block for worker_url."""
        last_idx = len(hashes) - 1
        stride = self.record_stride
        indices = list(range(0, last_idx, stride))
        indices.append(last_idx)
        for idx in indices:
            h = hashes[idx]
            workers = self._entries.get(h)
            if workers is None:
                workers = OrderedDict()
                self._entries[h] = workers
            else:
                self._entries.move_to_end(h)
            workers[worker_url] = None
            workers.move_to_end(worker_url)
            if len(workers) > self.max_workers_per_block:
                workers.popitem(last=False)
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def remove_worker(self, worker_url: str) -> None:
        empty_keys: list[int] = []
        for h, workers in self._entries.items():
            if worker_url in workers:
                workers.pop(worker_url, None)
                if not workers:
                    empty_keys.append(h)
        for h in empty_keys:
            self._entries.pop(h, None)

    def clear(self) -> None:
        self._entries.clear()


def run_router(config: MilesRouterConfig):
    """
    Run the Miles router with the specified configuration.
    """
    # Spawned as a fresh interpreter, so it inherits no logging config.
    configure_logger_raw("miles_router")
    # Visible to `pkill -9 miles`; without this the daemon inherits "python".
    setproctitle.setproctitle("miles-router")

    # Initialize the router with tokenizer and lazy worker initialization
    miles_router = MilesRouter(config, verbose=False)

    # Start the server
    uvicorn.run(miles_router.app, host=config.host, port=config.port, log_level="warning", access_log=False)


class MilesRouter:
    def __init__(self, config: MilesRouterConfig, verbose=False):
        """Initialize the miles-router with SGLang router address"""
        self.config = config
        self.verbose = verbose

        self.app = FastAPI()
        self.app.router.on_startup.append(self._start_background_health_check)

        # URL -> Active Request Count (load state)
        self.worker_request_counts: dict[str, int] = {}
        # URL -> Consecutive Failures
        self.worker_failure_counts: dict[str, int] = {}
        # Quarantined workers excluded from routing pool
        self.dead_workers: set[str] = set()
        # Prompt prefix -> worker URLs for KV-cache-aware routing
        self._prefix_cache = _PrefixAffinityCache()

        self.client = httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=config.max_connections,
                max_keepalive_connections=config.max_connections,
            ),
            timeout=httpx.Timeout(config.timeout),
        )

        self._setup_routes()

    def _setup_routes(self):
        """Setup all the HTTP routes except catch-all proxy"""
        # sglang-router api
        self.app.post("/workers")(self.create_worker)
        self.app.get("/workers")(self.get_workers)
        self.app.delete("/workers/{worker_id:path}")(self.delete_worker)
        # sglang-router <= 0.2.1 api
        self.app.post("/add_worker")(self.add_worker)
        self.app.post("/remove_worker")(self.remove_worker)
        self.app.get("/list_workers")(self.list_workers)
        # Catch-all route for proxying to SGLang - must be registered LAST
        self.app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])(self.proxy)

    async def _start_background_health_check(self):
        asyncio.create_task(self._health_check_loop())

    async def _check_worker_health(self, url):
        """Encapsulated health check logic for better maintainability."""
        try:
            response = await self.client.get(f"{url}/health", timeout=5.0)
            if response.status_code == 200:
                return url, True
            logger.debug(f"[miles-router] Worker {url} is unhealthy (Status: {response.status_code})")
        except Exception as e:
            logger.debug(f"[miles-router] Worker {url} health check failed: {e}")
        return url, False

    async def _health_check_loop(self):
        """Background loop to monitor worker health and adjust routing pool."""
        interval = self.config.health_check_interval
        threshold = self.config.health_check_failure_threshold

        while True:
            try:
                await asyncio.sleep(interval)

                urls = [u for u in self.worker_request_counts if u not in self.dead_workers]
                if not urls:
                    continue

                results = await asyncio.gather(*(self._check_worker_health(url) for url in urls))

                for url, is_healthy in results:
                    if url not in self.worker_request_counts:
                        continue
                    if not is_healthy:
                        failures = self.worker_failure_counts.get(url, 0) + 1
                        self.worker_failure_counts[url] = failures

                        if failures >= threshold:
                            logger.warning(
                                f"[miles-router] Worker {url} failed {threshold} consecutive health checks. Marking as DEAD."
                            )
                            self.dead_workers.add(url)
                            # TODO (chenyang): Connect back 'dead' workers requires a mechanism to sync
                            # model versions to avoid off-policy issues from stale weights, since these
                            # dead workers' parameters may not be refitted.
                    else:
                        self.worker_failure_counts[url] = 0

                logger.debug(
                    f"[miles-router] Health check complete. {len(self.worker_request_counts) - len(self.dead_workers)} workers healthy."
                )

            except asyncio.CancelledError:
                logger.warning("[miles-router] Background health check loop is being cancelled.")
                raise
            except Exception as e:
                logger.error(f"[miles-router] Unexpected error in health check loop: {e}", exc_info=True)
                await asyncio.sleep(5)

    async def proxy(self, request: Request, path: str):
        """Proxy all other requests to the SGLang router"""
        result = await self.do_proxy(request, path)
        return self.build_proxy_response(result)

    async def do_proxy(
        self,
        request: Request,
        path: str,
        body: bytes | None = None,
        headers: dict | None = None,
    ) -> dict:
        """Core proxy logic. Returns dict with request_body, response_body, status_code, headers."""
        if body is None:
            body = await request.body()
        if headers is None:
            headers = dict(request.headers)
        if body is not None:
            headers = {k: v for k, v in headers.items() if k.lower() not in ("content-length", "transfer-encoding")}

        normalized_path = path.rstrip("/")
        prefix_hashes: list[int] | None = None
        if (
            self.config.prefix_routing
            and request.method == "POST"
            and body
            and normalized_path.endswith("generate")
        ):
            prefix_hashes = compute_prefix_hashes(body)
        elif normalized_path.endswith("flush_cache"):
            self._prefix_cache.clear()

        worker_url = self._use_url(prefix_hashes)
        url = f"{worker_url}/{path}"

        try:
            response = await self.client.request(request.method, url, content=body, headers=headers)
            content = await response.aread()
            return {
                "request_body": body,
                "response_body": content,
                "status_code": response.status_code,
                "headers": dict(response.headers),
            }
        finally:
            self._finish_url(worker_url)

    def build_proxy_response(self, result: dict) -> Response:
        """Build HTTP response from proxy result without re-parsing/re-serializing JSON payloads."""
        content = result["response_body"]
        status_code = result["status_code"]
        media_type: str | None = None
        cleaned_headers: dict[str, str] = {}
        for k, v in result["headers"].items():
            kl = k.lower()
            if kl in ("content-length", "transfer-encoding", "server", "date"):
                continue
            if kl == "content-type":
                media_type = v
                continue
            cleaned_headers[k] = v
        return Response(content=content, status_code=status_code, headers=cleaned_headers, media_type=media_type)

    async def add_worker(self, request: Request):
        """Add a new worker to the router.
        Supports providing the URL via query string or JSON body.
        Examples:
        - POST /add_worker?url=http://127.0.0.1:10090
        - POST /add_worker  with body {"url": "http://127.0.0.1:10090"}
        """
        worker_url = await self._parse_worker_url(request)
        if not worker_url:
            return JSONResponse(
                status_code=400, content={"error": "worker_url is required (use query ?url=... or JSON body)"}
            )

        self._add_worker_url(worker_url)
        return {"status": "success", "worker_urls": self.worker_request_counts}

    async def remove_worker(self, request: Request):
        """Remove a worker from the router, using the same URL conventions as add_worker."""
        worker_url = await self._parse_worker_url(request)
        if worker_url is None:
            return JSONResponse(
                status_code=400, content={"error": "worker_url is required (use query ?url=... or JSON body)"}
            )

        self._remove_worker_url(worker_url)
        return {"status": "success", "worker_urls": self.worker_request_counts}

    async def create_worker(self, request: Request):
        """POST /workers with body {"url", "worker_type"}, as sgl-router takes it."""
        body = await request.body()
        payload = json.loads(body) if body else {}
        worker_url = payload.get("url")
        if not worker_url:
            return JSONResponse(status_code=400, content={"error": "url is required in the JSON body"})
        if payload.get("worker_type", "regular") != "regular":
            return JSONResponse(
                status_code=400, content={"error": "miles router serves only regular workers (no PD disaggregation)"}
            )

        self._add_worker_url(worker_url)
        return {"status": "success", "worker_id": _worker_id(worker_url)}

    async def get_workers(self, request: Request):
        return {"workers": [{"id": _worker_id(url), "url": url} for url in self.worker_request_counts]}

    async def delete_worker(self, worker_id: str):
        # the path is percent-decoded before routing, so the id arrives as the url itself
        self._remove_worker_url(worker_id)
        return {"status": "success"}

    def _add_worker_url(self, worker_url: str) -> None:
        if worker_url not in self.worker_request_counts:
            self.worker_request_counts[worker_url] = 0
            self.worker_failure_counts[worker_url] = 0
            self.dead_workers.discard(worker_url)
            if self.verbose:
                print(f"[miles-router] Added new worker: {worker_url}")

    def _remove_worker_url(self, worker_url: str) -> None:
        self.worker_request_counts.pop(worker_url, None)
        self.worker_failure_counts.pop(worker_url, None)
        self.dead_workers.discard(worker_url)
        self._prefix_cache.remove_worker(worker_url)
        logger.info(f"[miles-router] Removed worker: {worker_url}")

    async def _parse_worker_url(self, request: Request) -> str | None:
        if worker_url := request.query_params.get("url") or request.query_params.get("worker_url"):
            return worker_url

        body = await request.body()
        payload = json.loads(body) if body else {}
        return payload.get("url") or payload.get("worker_url")

    async def list_workers(self, request: Request):
        """List all registered workers"""
        return {"urls": list(self.worker_request_counts.keys())}

    def _use_url(self, prefix_hashes: list[int] | None = None) -> str:
        """Select a healthy worker URL, preferring longest KV-prefix affinity within load-balance bounds."""
        if not self.dead_workers:
            candidates = self.worker_request_counts
        else:
            candidates = {w: c for w, c in self.worker_request_counts.items() if w not in self.dead_workers}
        if not candidates:
            raise RuntimeError("No healthy workers available in the pool")

        min_url, min_load = min(candidates.items(), key=lambda item: item[1])
        url: str | None = None
        if prefix_hashes and self.config.prefix_routing and len(candidates) > 1:
            url = self._prefix_cache.match_worker(
                prefix_hashes,
                self.worker_request_counts,
                self.dead_workers,
                min_load=min_load,
                abs_threshold=self.config.balance_abs_threshold,
                rel_threshold=self.config.balance_rel_threshold,
            )
        if url is None:
            url = min_url

        self.worker_request_counts[url] += 1
        if prefix_hashes and self.config.prefix_routing:
            self._prefix_cache.record(prefix_hashes, url)
        return url

    def _finish_url(self, url: str) -> None:
        """Mark the request to the given URL as finished"""
        if (count := self.worker_request_counts.get(url)) is None or count == 0:
            logger.info(f"[miles-router] Request to {url} finished after the worker was deregistered; ignoring")
            return
        self.worker_request_counts[url] = count - 1


def _worker_id(worker_url: str) -> str:
    # quoted so the id is one path segment of DELETE /workers/{id}
    return quote(worker_url, safe="")


if __name__ == "__main__":
    run_router(parse_config_argv(MilesRouterConfig, sys.argv[1:]))
