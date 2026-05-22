import logging
import os
import re
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from logging.handlers import RotatingFileHandler
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import kopf
from kubernetes import client, config
from kubernetes.client.exceptions import ApiException
from kubernetes.config.config_exception import ConfigException
from prometheus_client import Counter, Gauge, Histogram, start_http_server

API_GROUP = "llm.platform"
API_VERSION = "v1alpha1"
PLURAL = "llmdeployments"
KIND = "LLMDeployment"

VLLM_IMAGE = os.getenv("VLLM_IMAGE", "vllm/vllm-openai:latest")
VLLM_CPU_IMAGE = os.getenv("VLLM_CPU_IMAGE", "vllm/vllm-openai-cpu:latest-x86_64")
VLLM_PORT = int(os.getenv("VLLM_PORT", "8000"))
GPU_RESOURCE = os.getenv("GPU_RESOURCE", "nvidia.com/gpu")
CPU_REQUEST_MILLICORES = int(os.getenv("CPU_REQUEST_MILLICORES", "250"))
CPU_LIMIT_MILLICORES = int(os.getenv("CPU_LIMIT_MILLICORES", "1000"))
MAX_CPU_PER_CONTAINER_MILLICORES = int(os.getenv("MAX_CPU_PER_CONTAINER_MILLICORES", "8000"))
MEMORY_REQUEST = os.getenv("MEMORY_REQUEST", "6Gi")
MEMORY_LIMIT = os.getenv("MEMORY_LIMIT", "6Gi")
GPU_MEMORY_REQUEST = os.getenv("GPU_MEMORY_REQUEST", "6Gi")
GPU_MEMORY_LIMIT = os.getenv("GPU_MEMORY_LIMIT", "6Gi")
CPU_MEMORY_REQUEST = os.getenv("CPU_MEMORY_REQUEST", "6Gi")
CPU_MEMORY_LIMIT = os.getenv("CPU_MEMORY_LIMIT", "6Gi")
STARTUP_PROBE_PERIOD_SECONDS = int(os.getenv("STARTUP_PROBE_PERIOD_SECONDS", "10"))
STARTUP_PROBE_FAILURE_THRESHOLD = int(os.getenv("STARTUP_PROBE_FAILURE_THRESHOLD", "180"))
STARTUP_PROBE_TIMEOUT_SECONDS = int(os.getenv("STARTUP_PROBE_TIMEOUT_SECONDS", "2"))
TERMINAL_POD_CLEANUP_GRACE_SECONDS = int(os.getenv("TERMINAL_POD_CLEANUP_GRACE_SECONDS", "90"))
STATUS_UNKNOWN_POD_CLEANUP_GRACE_SECONDS = int(
    os.getenv("STATUS_UNKNOWN_POD_CLEANUP_GRACE_SECONDS", "120")
)
STATUS_SYNC_INTERVAL_SECONDS = int(os.getenv("STATUS_SYNC_INTERVAL_SECONDS", "20"))
CLUSTER_STABILIZATION_GRACE_SECONDS = int(
    os.getenv("CLUSTER_STABILIZATION_GRACE_SECONDS", "300")
)
DIAGNOSTIC_POD_CLEANUP_ENABLED = str(
    os.getenv("DIAGNOSTIC_POD_CLEANUP_ENABLED", "true")
).strip().lower() in {"1", "true", "yes", "on"}
DIAGNOSTIC_POD_CLEANUP_GRACE_SECONDS = int(
    os.getenv("DIAGNOSTIC_POD_CLEANUP_GRACE_SECONDS", "300")
)
DIAGNOSTIC_POD_NAME_PREFIXES = tuple(
    prefix.strip()
    for prefix in os.getenv("DIAGNOSTIC_POD_NAME_PREFIXES", "cpu-info-,gpu-info-,netcheck-").split(",")
    if prefix.strip()
)
ADMISSION_ERROR_REASON = os.getenv("ADMISSION_ERROR_REASON", "UnexpectedAdmissionError")
ADMISSION_ERROR_REASONS = tuple(
    reason.strip()
    for reason in os.getenv(
        "ADMISSION_ERROR_REASONS",
        f"{ADMISSION_ERROR_REASON},OutOfcpu,OutOfmemory,OutOfMemory",
    ).split(",")
    if reason.strip()
)
ADMISSION_ERROR_REASONS_LOWER = tuple(reason.lower() for reason in ADMISSION_ERROR_REASONS)
FAILED_POD_CIRCUIT_BREAKER_THRESHOLD = int(
    os.getenv("FAILED_POD_CIRCUIT_BREAKER_THRESHOLD", "5")
)
FAILED_POD_WINDOW_SECONDS = int(os.getenv("FAILED_POD_WINDOW_SECONDS", "300"))
ILLEGAL_INSTRUCTION_EXIT_CODE = int(os.getenv("ILLEGAL_INSTRUCTION_EXIT_CODE", "132"))
ILLEGAL_INSTRUCTION_CIRCUIT_BREAKER_THRESHOLD = int(
    os.getenv("ILLEGAL_INSTRUCTION_CIRCUIT_BREAKER_THRESHOLD", "3")
)
ILLEGAL_INSTRUCTION_WINDOW_SECONDS = int(os.getenv("ILLEGAL_INSTRUCTION_WINDOW_SECONDS", "300"))
RUNTIME_RESTART_EXIT_CODES_RAW = os.getenv("RUNTIME_RESTART_EXIT_CODES", "137")
RUNTIME_RESTART_CIRCUIT_BREAKER_THRESHOLD = int(
    os.getenv("RUNTIME_RESTART_CIRCUIT_BREAKER_THRESHOLD", "8")
)
RUNTIME_RESTART_WINDOW_SECONDS = int(os.getenv("RUNTIME_RESTART_WINDOW_SECONDS", "900"))
RUNTIME_RESTART_MIN_POD_AGE_SECONDS = int(
    os.getenv("RUNTIME_RESTART_MIN_POD_AGE_SECONDS", "120")
)
AUTO_RECOVERY_ENABLED = str(os.getenv("AUTO_RECOVERY_ENABLED", "true")).strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
AUTO_RECOVERY_INITIAL_BACKOFF_SECONDS = int(
    os.getenv("AUTO_RECOVERY_INITIAL_BACKOFF_SECONDS", "90")
)
AUTO_RECOVERY_MAX_BACKOFF_SECONDS = int(os.getenv("AUTO_RECOVERY_MAX_BACKOFF_SECONDS", "900"))
MAX_MODEL_LEN_CIRCUIT_BREAKER_THRESHOLD = int(
    os.getenv("MAX_MODEL_LEN_CIRCUIT_BREAKER_THRESHOLD", "1")
)
MAX_MODEL_LEN_WINDOW_SECONDS = int(os.getenv("MAX_MODEL_LEN_WINDOW_SECONDS", "1800"))
MAX_MODEL_LEN_HARD_LIMIT = int(os.getenv("MAX_MODEL_LEN_HARD_LIMIT", "8192"))
MODEL_MAX_MODEL_LEN_OVERRIDES_RAW = os.getenv(
    "MODEL_MAX_MODEL_LEN_OVERRIDES",
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B=4096,"
        "tiiuae/Falcon3-1B-Base=4096,"
        "tiiuae/Falcon3-1B-Instruct=4096,"
        "tiiuae/Falcon3-3B-Base=4096,"
        "tiiuae/Falcon3-3B-Instruct=4096,"
        "HuggingFaceTB/SmolLM-135M=4096,"
        "HuggingFaceTB/SmolLM-360M=4096,"
        "HuggingFaceTB/SmolLM2-135M-Instruct=4096,"
        "HuggingFaceTB/SmolLM2-360M-Instruct=4096,"
        "google/gemma-3-1b-it=4096,"
        "google/gemma-2-2b-it=4096,"
        "google/gemma-3-4b-it=4096,"
        "Qwen/QwQ-0.5B=4096,"
        "Qwen/Qwen2-0.5B=4096,"
        "Qwen/Qwen2-0.5B-Instruct=4096,"
        "Qwen/Qwen2.5-0.5B=4096,"
        "Qwen/Qwen2.5-0.5B-Instruct=4096,"
        "Qwen/Qwen2.5-Coder-0.5B-Instruct=4096,"
        "Qwen/Qwen3-0.6B=4096,"
        "Qwen/Qwen2.5-1.5B-Instruct=4096,"
        "Qwen/Qwen3-1.7B=4096,"
        "Qwen/Qwen2.5-3B-Instruct=4096,"
        "HuggingFaceTB/SmolVLM-256M-Instruct=8192,"
        "HuggingFaceTB/SmolVLM-500M-Instruct=4096,"
        "HuggingFaceTB/SmolVLM2-2.2B-Instruct=8192,"
        "vikhyatk/moondream2=4096,"
        "OpenGVLab/InternVL2-1B=4096,"
        "OpenGVLab/InternVL2-2B=4096,"
        "Qwen/Qwen2.5-VL-3B-Instruct=4096,"
        "microsoft/Phi-3.5-vision-instruct=2048"
    ),
)
MODEL_GPU_MEMORY_REQUEST_OVERRIDES_RAW = os.getenv(
    "MODEL_GPU_MEMORY_REQUEST_OVERRIDES",
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B=4Gi,"
        "tiiuae/Falcon3-1B-Base=4Gi,"
        "tiiuae/Falcon3-1B-Instruct=4Gi,"
        "tiiuae/Falcon3-3B-Base=7Gi,"
        "tiiuae/Falcon3-3B-Instruct=7Gi,"
        "HuggingFaceTB/SmolLM-135M=4Gi,"
        "HuggingFaceTB/SmolLM-360M=6Gi,"
        "HuggingFaceTB/SmolLM2-135M-Instruct=4Gi,"
        "HuggingFaceTB/SmolLM2-360M-Instruct=6Gi,"
        "google/gemma-3-1b-it=4Gi,"
        "google/gemma-2-2b-it=6Gi,"
        "google/gemma-3-4b-it=7Gi,"
        "Qwen/QwQ-0.5B=4Gi,"
        "Qwen/Qwen2-0.5B=6Gi,"
        "Qwen/Qwen2-0.5B-Instruct=6Gi,"
        "Qwen/Qwen2.5-0.5B=6Gi,"
        "Qwen/Qwen2.5-0.5B-Instruct=6Gi,"
        "Qwen/Qwen2.5-Coder-0.5B-Instruct=6Gi,"
        "Qwen/Qwen3-0.6B=6Gi,"
        "Qwen/Qwen2.5-1.5B-Instruct=4Gi,"
        "Qwen/Qwen3-1.7B=4Gi,"
        "Qwen/Qwen2.5-3B-Instruct=7Gi,"
        "HuggingFaceTB/SmolVLM-256M-Instruct=4Gi,"
        "HuggingFaceTB/SmolVLM-500M-Instruct=5Gi,"
        "HuggingFaceTB/SmolVLM2-2.2B-Instruct=6Gi,"
        "vikhyatk/moondream2=4Gi,"
        "OpenGVLab/InternVL2-1B=5Gi,"
        "OpenGVLab/InternVL2-2B=6Gi,"
        "Qwen/Qwen2.5-VL-3B-Instruct=6Gi,"
        "microsoft/Phi-3.5-vision-instruct=6Gi"
    ),
)
MODEL_CPU_MEMORY_REQUEST_OVERRIDES_RAW = os.getenv(
    "MODEL_CPU_MEMORY_REQUEST_OVERRIDES",
    (
        "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B=4Gi,"
        "tiiuae/Falcon3-1B-Base=4Gi,"
        "tiiuae/Falcon3-1B-Instruct=4Gi,"
        "tiiuae/Falcon3-3B-Base=7Gi,"
        "tiiuae/Falcon3-3B-Instruct=7Gi,"
        "HuggingFaceTB/SmolLM-135M=4Gi,"
        "HuggingFaceTB/SmolLM-360M=6Gi,"
        "HuggingFaceTB/SmolLM2-135M-Instruct=4Gi,"
        "HuggingFaceTB/SmolLM2-360M-Instruct=6Gi,"
        "google/gemma-3-1b-it=4Gi,"
        "google/gemma-2-2b-it=6Gi,"
        "google/gemma-3-4b-it=7Gi,"
        "Qwen/QwQ-0.5B=4Gi,"
        "Qwen/Qwen2-0.5B=6Gi,"
        "Qwen/Qwen2-0.5B-Instruct=6Gi,"
        "Qwen/Qwen2.5-0.5B=6Gi,"
        "Qwen/Qwen2.5-0.5B-Instruct=6Gi,"
        "Qwen/Qwen2.5-Coder-0.5B-Instruct=6Gi,"
        "Qwen/Qwen3-0.6B=6Gi,"
        "Qwen/Qwen2.5-1.5B-Instruct=4Gi,"
        "Qwen/Qwen3-1.7B=4Gi,"
        "Qwen/Qwen2.5-3B-Instruct=7Gi,"
        "HuggingFaceTB/SmolVLM-256M-Instruct=4Gi,"
        "HuggingFaceTB/SmolVLM-500M-Instruct=5Gi,"
        "HuggingFaceTB/SmolVLM2-2.2B-Instruct=6Gi,"
        "vikhyatk/moondream2=4Gi,"
        "OpenGVLab/InternVL2-1B=5Gi,"
        "OpenGVLab/InternVL2-2B=6Gi,"
        "Qwen/Qwen2.5-VL-3B-Instruct=6Gi,"
        "microsoft/Phi-3.5-vision-instruct=6Gi"
    ),
)
VLLM_CPU_KVCACHE_SPACE = os.getenv("VLLM_CPU_KVCACHE_SPACE", "1").strip()
HF_TOKEN_SECRET_NAME = os.getenv("HF_TOKEN_SECRET_NAME", "").strip()
HF_TOKEN_SECRET_KEY = os.getenv("HF_TOKEN_SECRET_KEY", "token").strip() or "token"
CPU_FEATURE_LABEL_PREFIX = os.getenv("CPU_FEATURE_LABEL_PREFIX", "feature.node.kubernetes.io/cpu-cpuid.")
CPU_REQUIRED_FEATURES_DEFAULT = os.getenv("CPU_REQUIRED_FEATURES_DEFAULT", "avx2")
CPU_REQUIRED_FEATURES_OVERRIDES_RAW = os.getenv("CPU_REQUIRED_FEATURES_OVERRIDES", "")
GPU_COMPUTE_MAJOR_LABEL = os.getenv("GPU_COMPUTE_MAJOR_LABEL", "nvidia.com/gpu.compute.major")
GPU_COMPUTE_MINOR_LABEL = os.getenv("GPU_COMPUTE_MINOR_LABEL", "nvidia.com/gpu.compute.minor")
GPU_MIN_COMPUTE_CAPABILITY_DEFAULT = os.getenv("GPU_MIN_COMPUTE_CAPABILITY_DEFAULT", "7.0")
GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES_RAW = os.getenv("GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES", "")
MODEL_CACHE_PVC_NAME = os.getenv("MODEL_CACHE_PVC_NAME", "vllm-model-cache").strip()
MODEL_CACHE_VOLUME_NAME = os.getenv("MODEL_CACHE_VOLUME_NAME", "model-cache").strip() or "model-cache"
MODEL_CACHE_MOUNT_PATH = os.getenv("MODEL_CACHE_MOUNT_PATH", "/model-cache").strip()
MODEL_CACHE_NODE_NAME = os.getenv("MODEL_CACHE_NODE_NAME", "gpu-worker-v100").strip()
MODEL_CACHE_GPU_ONLY = os.getenv("MODEL_CACHE_GPU_ONLY", "true").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MINIO_MODEL_CACHE_ENABLED = os.getenv("MINIO_MODEL_CACHE_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MINIO_MODEL_CACHE_ENDPOINT = os.getenv("MINIO_MODEL_CACHE_ENDPOINT", "minio-model-cache:9000").strip()
MINIO_MODEL_CACHE_BUCKET = os.getenv("MINIO_MODEL_CACHE_BUCKET", "llm-model-cache").strip()
MINIO_MODEL_CACHE_PREFIX = os.getenv("MINIO_MODEL_CACHE_PREFIX", "hf-cache").strip("/")
MINIO_MODEL_CACHE_USE_TLS = os.getenv("MINIO_MODEL_CACHE_USE_TLS", "false").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MINIO_MODEL_CACHE_PREFETCH_IMAGE = os.getenv(
    "MINIO_MODEL_CACHE_PREFETCH_IMAGE",
    "quay.io/minio/mc:RELEASE.2025-04-16T18-13-26Z",
).strip()
MINIO_MODEL_CACHE_STRICT = os.getenv("MINIO_MODEL_CACHE_STRICT", "false").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_NAME = os.getenv(
    "MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_NAME",
    "minio-model-cache-credentials",
).strip()
MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_KEY = os.getenv(
    "MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_KEY",
    "accesskey",
).strip()
MINIO_MODEL_CACHE_SECRET_KEY_SECRET_NAME = os.getenv(
    "MINIO_MODEL_CACHE_SECRET_KEY_SECRET_NAME",
    "minio-model-cache-credentials",
).strip()
MINIO_MODEL_CACHE_SECRET_KEY_SECRET_KEY = os.getenv(
    "MINIO_MODEL_CACHE_SECRET_KEY_SECRET_KEY",
    "secretkey",
).strip()
LOG_TO_FILE = os.getenv("LOG_TO_FILE", "true").lower() in ("1", "true", "yes", "on")
LOG_FILE_PATH = os.getenv("LOG_FILE_PATH", "/tmp/llmdeployment-vllm-controller.log")
LOG_FILE_MAX_BYTES = int(os.getenv("LOG_FILE_MAX_BYTES", str(10 * 1024 * 1024)))
LOG_FILE_BACKUP_COUNT = int(os.getenv("LOG_FILE_BACKUP_COUNT", "3"))
DEFAULT_ACCELERATOR = os.getenv("DEFAULT_ACCELERATOR", "gpu").lower()
METRICS_PORT = int(os.getenv("METRICS_PORT", "9090"))
WATCH_NAMESPACE = os.getenv("WATCH_NAMESPACE", "hse-llm-project")
GATEWAY_API_GROUP = os.getenv("GATEWAY_API_GROUP", "gateway.networking.k8s.io")
GATEWAY_API_VERSION = os.getenv("GATEWAY_API_VERSION", "v1")
GATEWAY_HTTPROUTE_PLURAL = os.getenv("GATEWAY_HTTPROUTE_PLURAL", "httproutes")
EXPOSE_DOMAIN = os.getenv("EXPOSE_DOMAIN", "hse-llm.internal")
EXPOSE_DEFAULT_ENABLED = os.getenv("EXPOSE_DEFAULT_ENABLED", "false").lower() in (
    "1",
    "true",
    "yes",
    "on",
)
EXPOSE_GATEWAY_NAME = os.getenv("EXPOSE_GATEWAY_NAME", "web-gateway")
EXPOSE_GATEWAY_NAMESPACE = os.getenv("EXPOSE_GATEWAY_NAMESPACE", "")
EXPOSE_PATH_PREFIX = os.getenv("EXPOSE_PATH_PREFIX", "/")
FEATURE_SPLIT_RE = re.compile(r"[,\s]+")
COMPUTE_CAPABILITY_RE = re.compile(r"^\s*(\d+)(?:\.(\d+))?\s*$")
HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])$"
)
MAX_MODEL_LEN_ERROR_PATTERNS = (
    re.compile(r"user[- ]specified max[_ -]?model[_ -]?len", re.IGNORECASE),
    re.compile(r"greater than the derived max[_ -]?model[_ -]?len", re.IGNORECASE),
    re.compile(r"max[_ -]?model[_ -]?len.*greater than", re.IGNORECASE),
)

apps_api: Optional[client.AppsV1Api] = None
core_api: Optional[client.CoreV1Api] = None
metrics_server_started = False
CONTROLLER_STARTED_MONOTONIC = time.monotonic()
AUTO_RECOVERY_STATE: Dict[str, Dict[str, Any]] = {}
AUTO_RECOVERY_STATE_LOCK = threading.Lock()

RECONCILE_TOTAL = Counter(
    "platform_operator_reconcile_total",
    "Total reconcile cycles",
    ["event_type", "result"],
)

RECONCILE_DURATION = Histogram(
    "platform_operator_reconcile_duration_seconds",
    "Duration of reconcile cycles",
    ["event_type"],
    buckets=[0.1, 0.5, 1, 2, 5, 10, 30, 60],
)

DEPLOYMENT_STATUS = Gauge(
    "platform_operator_deployment_status",
    "Number of LLMDeployments by phase",
    ["phase"],
)

RECONCILE_ERRORS = Counter(
    "platform_operator_reconcile_errors_total",
    "Total reconcile errors",
    ["event_type", "error_type"],
)
for _event_type in ("create", "update", "delete", "resume"):
    for _result in ("success", "error"):
        RECONCILE_TOTAL.labels(event_type=_event_type, result=_result).inc(0)
for _phase in ("Pending", "Running", "Failed"):
    DEPLOYMENT_STATUS.labels(phase=_phase).set(0)
RECONCILE_ERRORS.labels(event_type="unknown", error_type="unknown").inc(0)


def _parse_model_max_model_len_overrides(raw: str) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for item in raw.split(","):
        token = item.strip()
        if not token or "=" not in token:
            continue
        model_name, raw_limit = token.split("=", 1)
        model_name = model_name.strip()
        raw_limit = raw_limit.strip()
        if not model_name or not raw_limit:
            continue
        try:
            parsed_limit = int(raw_limit)
        except ValueError:
            continue
        if parsed_limit > 0:
            result[model_name.lower()] = parsed_limit
    return result


def _sanitize_model_cache_key_segment(raw: Any, *, fallback: str) -> str:
    value = str(raw or "").strip()
    if not value:
        return fallback
    normalized = re.sub(r"[^a-zA-Z0-9._-]+", "-", value)
    normalized = normalized.strip(".-_")
    return normalized or fallback


def _parse_model_string_overrides(raw: str) -> Dict[str, str]:
    result: Dict[str, str] = {}
    for item in str(raw).split(","):
        token = item.strip()
        if not token or "=" not in token:
            continue
        model_name, raw_value = token.split("=", 1)
        model_key = model_name.strip().lower()
        value = raw_value.strip()
        if model_key and value:
            result[model_key] = value
    return result


def _parse_feature_list(raw: str) -> set[str]:
    if not raw:
        return set()
    result: set[str] = set()
    for token in FEATURE_SPLIT_RE.split(str(raw).strip()):
        normalized = token.strip().lower()
        if normalized:
            result.add(normalized)
    return result


def _parse_model_feature_overrides(raw: str) -> Dict[str, set[str]]:
    result: Dict[str, set[str]] = {}
    for item in str(raw).split(";"):
        token = item.strip()
        if not token or "=" not in token:
            continue
        model_name, raw_features = token.split("=", 1)
        model_key = model_name.strip().lower()
        features = _parse_feature_list(raw_features)
        if model_key and features:
            result[model_key] = features
    return result


def _parse_exit_codes(raw: str) -> set[int]:
    result: set[int] = set()
    for token in str(raw).split(","):
        code_text = token.strip()
        if not code_text:
            continue
        try:
            code = int(code_text)
        except ValueError:
            continue
        if code >= 0:
            result.add(code)
    return result


def _parse_compute_capability(raw: Any) -> Optional[Tuple[int, int]]:
    if raw is None:
        return None
    match = COMPUTE_CAPABILITY_RE.match(str(raw))
    if not match:
        return None
    major = int(match.group(1))
    minor = int(match.group(2) or "0")
    if major < 0 or minor < 0:
        return None
    return major, minor


def _format_compute_capability(value: Tuple[int, int]) -> str:
    return f"{value[0]}.{value[1]}"


def _parse_model_compute_capability_overrides(raw: str) -> Dict[str, Tuple[int, int]]:
    result: Dict[str, Tuple[int, int]] = {}
    for item in str(raw).split(";"):
        token = item.strip()
        if not token or "=" not in token:
            continue
        model_name, raw_cap = token.split("=", 1)
        model_key = model_name.strip().lower()
        capability = _parse_compute_capability(raw_cap.strip())
        if model_key and capability is not None:
            result[model_key] = capability
    return result


MODEL_MAX_MODEL_LEN_OVERRIDES = _parse_model_max_model_len_overrides(
    MODEL_MAX_MODEL_LEN_OVERRIDES_RAW
)
MODEL_GPU_MEMORY_REQUEST_OVERRIDES = _parse_model_string_overrides(
    MODEL_GPU_MEMORY_REQUEST_OVERRIDES_RAW
)
MODEL_CPU_MEMORY_REQUEST_OVERRIDES = _parse_model_string_overrides(
    MODEL_CPU_MEMORY_REQUEST_OVERRIDES_RAW
)
CPU_REQUIRED_FEATURES_OVERRIDES = _parse_model_feature_overrides(CPU_REQUIRED_FEATURES_OVERRIDES_RAW)
GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES = _parse_model_compute_capability_overrides(
    GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES_RAW
)
RUNTIME_RESTART_EXIT_CODES = _parse_exit_codes(RUNTIME_RESTART_EXIT_CODES_RAW) or {137}
GPU_MIN_COMPUTE_CAPABILITY_DEFAULT_PARSED = _parse_compute_capability(
    GPU_MIN_COMPUTE_CAPABILITY_DEFAULT
) or (0, 0)


def _configure_file_logging(logger: logging.Logger) -> None:
    if not LOG_TO_FILE:
        logger.info("File logging is disabled (LOG_TO_FILE=false).")
        return

    resolved_log_path = os.path.abspath(LOG_FILE_PATH)
    log_dir = os.path.dirname(resolved_log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        if isinstance(handler, RotatingFileHandler) and handler.baseFilename == resolved_log_path:
            return

    file_handler = RotatingFileHandler(
        resolved_log_path,
        maxBytes=LOG_FILE_MAX_BYTES,
        backupCount=LOG_FILE_BACKUP_COUNT,
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
    )
    root_logger.addHandler(file_handler)
    logger.info(
        "File logging enabled: path=%s maxBytes=%s backupCount=%s",
        resolved_log_path,
        LOG_FILE_MAX_BYTES,
        LOG_FILE_BACKUP_COUNT,
    )


def _start_metrics_http_server(logger: logging.Logger) -> None:
    global metrics_server_started
    if metrics_server_started:
        return
    try:
        start_http_server(METRICS_PORT)
    except OSError as exc:
        logger.warning("Prometheus metrics server on port %s was not started: %s", METRICS_PORT, exc)
        return
    metrics_server_started = True
    logger.info("Prometheus metrics server started on port %s.", METRICS_PORT)


def _update_deployment_status_metrics(logger: logging.Logger) -> None:
    try:
        api = client.CustomObjectsApi()
        items = api.list_namespaced_custom_object(
            group=API_GROUP,
            version=API_VERSION,
            namespace=WATCH_NAMESPACE,
            plural=PLURAL,
        ).get("items", [])
    except Exception as exc:
        logger.warning("Failed to update deployment status metrics: %s", exc)
        return

    counts = {"Pending": 0, "Running": 0, "Failed": 0}
    for item in items:
        status = item.get("status", {}) if isinstance(item, dict) else {}
        phase = str(status.get("phase") or "Pending")
        if phase not in counts:
            phase = "Pending"
        counts[phase] += 1

    for phase, value in counts.items():
        DEPLOYMENT_STATUS.labels(phase=phase).set(value)


@contextmanager
def _reconcile_metrics(event_type: str, logger: logging.Logger):
    started_at = time.monotonic()
    try:
        yield
    except Exception as exc:
        RECONCILE_TOTAL.labels(event_type=event_type, result="error").inc()
        RECONCILE_ERRORS.labels(
            event_type=event_type,
            error_type=type(exc).__name__,
        ).inc()
        raise
    else:
        RECONCILE_TOTAL.labels(event_type=event_type, result="success").inc()
    finally:
        RECONCILE_DURATION.labels(event_type=event_type).observe(time.monotonic() - started_at)
        _update_deployment_status_metrics(logger)


@kopf.on.startup()
def startup(settings: kopf.OperatorSettings, logger: logging.Logger, **_: Any) -> None:
    settings.persistence.finalizer = f"{API_GROUP}/finalizer"
    settings.posting.level = logging.INFO
    # Single controller replica in this project: disable leader-election peering objects.
    settings.peering.standalone = True

    try:
        config.load_incluster_config()
        logger.info("Kubernetes in-cluster config loaded.")
    except ConfigException:
        config.load_kube_config()
        logger.info("Kubernetes local kubeconfig loaded.")

    global apps_api, core_api
    apps_api = client.AppsV1Api()
    core_api = client.CoreV1Api()
    _start_metrics_http_server(logger)
    _update_deployment_status_metrics(logger)
    _configure_file_logging(logger)
    logger.info("LLMDeployment controller started.")


def _child_name(parent_name: str, suffix: str) -> str:
    max_parent_len = 63 - len(suffix) - 1
    trimmed = parent_name[:max_parent_len]
    return f"{trimmed}-{suffix}"


def _resource_names(llm_name: str) -> Tuple[str, str]:
    return _child_name(llm_name, "deploy"), _child_name(llm_name, "svc")


def _httproute_name(llm_name: str) -> str:
    return _child_name(llm_name, "route")


def _normalize_dns_label(raw: str) -> str:
    value = str(raw).strip().lower()
    value = re.sub(r"[^a-z0-9-]", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    if not value:
        return "llm"
    return value[:63].strip("-") or "llm"


def _validate_hostname(hostname: str) -> str:
    normalized = str(hostname).strip().lower()
    if not normalized:
        raise kopf.PermanentError("spec.expose.hostname must be a non-empty string.")
    if not HOSTNAME_RE.match(normalized):
        raise kopf.PermanentError(
            "spec.expose.hostname must be a valid DNS hostname (for example: model.hse-llm.internal)."
        )
    return normalized


def _normalized_expose(
    *,
    spec: Dict[str, Any],
    llm_name: str,
    namespace: str,
) -> Dict[str, Any]:
    raw_expose = spec.get("expose")
    if raw_expose is None:
        enabled = EXPOSE_DEFAULT_ENABLED
        raw_expose = {}
    elif isinstance(raw_expose, dict):
        enabled_raw = raw_expose.get("enabled", True)
        if not isinstance(enabled_raw, bool):
            raise kopf.PermanentError("spec.expose.enabled must be a boolean.")
        enabled = enabled_raw
    else:
        raise kopf.PermanentError("spec.expose must be an object.")

    if not enabled:
        return {"enabled": False}

    hostname_raw = str(raw_expose.get("hostname", "")).strip()
    if hostname_raw:
        hostname = _validate_hostname(hostname_raw)
    else:
        domain = _validate_hostname(EXPOSE_DOMAIN)
        hostname = f"{_normalize_dns_label(llm_name)}.{domain}"

    gateway_name = str(raw_expose.get("gatewayName", EXPOSE_GATEWAY_NAME)).strip()
    if not gateway_name:
        raise kopf.PermanentError("spec.expose.gatewayName must be a non-empty string.")

    gateway_namespace = (
        str(raw_expose.get("gatewayNamespace", "")).strip()
        or EXPOSE_GATEWAY_NAMESPACE.strip()
        or namespace
    )

    path_prefix = str(raw_expose.get("pathPrefix", EXPOSE_PATH_PREFIX)).strip() or "/"
    if not path_prefix.startswith("/"):
        raise kopf.PermanentError("spec.expose.pathPrefix must start with '/'.")

    return {
        "enabled": True,
        "hostname": hostname,
        "gatewayName": gateway_name,
        "gatewayNamespace": gateway_namespace,
        "pathPrefix": path_prefix,
    }


def _owner_reference(body: Dict[str, Any]) -> Dict[str, Any]:
    metadata = body.get("metadata", {})
    return {
        "apiVersion": f"{API_GROUP}/{API_VERSION}",
        "kind": KIND,
        "name": metadata["name"],
        "uid": metadata["uid"],
        "controller": True,
        "blockOwnerDeletion": True,
    }


def _labels(name: str, spec: Dict[str, Any], meta: Dict[str, Any]) -> Dict[str, str]:
    source_labels = (meta or {}).get("labels", {})
    missing = [k for k in ("team", "product") if not str(source_labels.get(k, "")).strip()]
    if missing:
        raise kopf.PermanentError(
            "metadata.labels.team and metadata.labels.product are required "
            f"(missing: {', '.join(missing)})."
        )

    def sanitize_label_value(raw: Any) -> str:
        value = str(raw)
        value = re.sub(r"[^A-Za-z0-9_.-]", "-", value)
        value = re.sub(r"^[^A-Za-z0-9]+", "", value)
        value = re.sub(r"[^A-Za-z0-9]+$", "", value)
        value = value[:63]
        if not value:
            return "unknown"
        if not re.match(r"^[A-Za-z0-9].*[A-Za-z0-9]$", value) and len(value) > 1:
            value = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", value)[:63]
        return value or "unknown"

    labels = {
        "app.kubernetes.io/name": "vllm-server",
        "app.kubernetes.io/instance": name,
        "app.kubernetes.io/managed-by": "llmdeployment-controller",
        "llm.platform/name": name,
        "llm.platform/component": "inference",
        "llm.platform/model-name": sanitize_label_value(spec["modelName"]),
        "llm.platform/model-version": sanitize_label_value(spec["modelVersion"]),
        "llm.platform/cluster-id": sanitize_label_value(spec["clusterId"]),
    }
    for key in ("team", "product"):
        labels[key] = str(source_labels[key])
    return labels


def _build_annotations(namespace: str, spec: Dict[str, Any]) -> Dict[str, str]:
    inference = _normalized_inference(spec)
    cpu_request_m, cpu_limit_m = _cpu_profile_for_spec(spec, inference)
    annotations: Dict[str, str] = {
        "llm.platform/cluster-id": str(spec["clusterId"]),
        "llm.platform/inference-accelerator": inference["accelerator"],
        "llm.platform/cpu-request": _format_cpu_millicores(cpu_request_m),
        "llm.platform/cpu-limit": _format_cpu_millicores(cpu_limit_m),
    }

    scaling = spec.get("scalingPolicyRef")
    if scaling:
        annotations["llm.platform/scaling-policy-ref"] = (
            f"{scaling.get('namespace', namespace)}/{scaling.get('name')}"
        )

    slo = spec.get("sloConfigRef")
    if slo:
        annotations["llm.platform/slo-config-ref"] = (
            f"{slo.get('namespace', namespace)}/{slo.get('name')}"
        )

    node_name = spec.get("nodeName")
    if node_name:
        annotations["llm.platform/node-name"] = str(node_name)

    node_selector = spec.get("nodeSelector")
    if node_selector:
        selector_summary = ",".join(f"{k}={v}" for k, v in sorted(node_selector.items()))
        annotations["llm.platform/node-selector"] = selector_summary[:253]

    cache_enabled = _should_enable_model_cache(spec, inference)
    if cache_enabled:
        annotations["llm.platform/model-cache-pvc"] = MODEL_CACHE_PVC_NAME
        annotations["llm.platform/model-cache-mount-path"] = MODEL_CACHE_MOUNT_PATH

    return annotations


def _pod_placement(spec: Dict[str, Any]) -> Dict[str, Any]:
    placement: Dict[str, Any] = {}

    node_name = spec.get("nodeName")
    if node_name is not None:
        node_name_str = str(node_name).strip()
        if not node_name_str:
            raise kopf.PermanentError("spec.nodeName must be a non-empty string.")
        placement["nodeName"] = node_name_str

    node_selector = spec.get("nodeSelector")
    if node_selector is not None:
        if not isinstance(node_selector, dict):
            raise kopf.PermanentError("spec.nodeSelector must be an object of string key/value labels.")
        normalized_selector = {
            str(key).strip(): str(value).strip() for key, value in node_selector.items()
        }
        if not normalized_selector or any(not k or not v for k, v in normalized_selector.items()):
            raise kopf.PermanentError(
                "spec.nodeSelector must contain at least one non-empty key/value pair."
            )
        placement["nodeSelector"] = normalized_selector

    if "nodeName" in placement and "nodeSelector" in placement:
        raise kopf.PermanentError("Use either spec.nodeName or spec.nodeSelector, not both.")

    return placement


def _normalized_inference(spec: Dict[str, Any]) -> Dict[str, Any]:
    inference = spec.get("inference") or {}
    accelerator = str(inference.get("accelerator", DEFAULT_ACCELERATOR)).strip().lower()
    if accelerator not in ("gpu", "cpu"):
        raise kopf.PermanentError("spec.inference.accelerator must be one of: gpu, cpu.")

    try:
        max_tokens = int(inference.get("maxTokens", 4096))
    except (TypeError, ValueError) as exc:
        raise kopf.PermanentError("spec.inference.maxTokens must be an integer.") from exc
    if max_tokens < 1:
        raise kopf.PermanentError("spec.inference.maxTokens must be >= 1.")

    dtype = str(inference.get("dtype", "float16")).strip()
    if not dtype:
        raise kopf.PermanentError("spec.inference.dtype must be a non-empty string.")

    try:
        gpu_memory_utilization = float(inference.get("gpuMemoryUtilization", 0.9))
    except (TypeError, ValueError) as exc:
        raise kopf.PermanentError(
            "spec.inference.gpuMemoryUtilization must be a float in (0, 1] for GPU mode."
        ) from exc
    if accelerator == "gpu" and not (0 < gpu_memory_utilization <= 1):
        raise kopf.PermanentError(
            "spec.inference.gpuMemoryUtilization must be in (0, 1] for GPU mode."
        )

    raw_cpu_request = str(inference.get("cpuRequest", "")).strip()
    raw_cpu_limit = str(inference.get("cpuLimit", "")).strip()

    cpu_request_m = _parse_cpu_millicores(raw_cpu_request) if raw_cpu_request else 0
    cpu_limit_m = _parse_cpu_millicores(raw_cpu_limit) if raw_cpu_limit else 0

    if raw_cpu_request and cpu_request_m <= 0:
        raise kopf.PermanentError(
            "spec.inference.cpuRequest must be a valid Kubernetes CPU quantity "
            "(e.g. 500m, 2)."
        )
    if raw_cpu_limit and cpu_limit_m <= 0:
        raise kopf.PermanentError(
            "spec.inference.cpuLimit must be a valid Kubernetes CPU quantity "
            "(e.g. 1000m, 4)."
        )

    if cpu_request_m > 0 and cpu_limit_m <= 0:
        cpu_limit_m = cpu_request_m
    elif cpu_limit_m > 0 and cpu_request_m <= 0:
        cpu_request_m = cpu_limit_m

    if cpu_request_m > 0 and cpu_limit_m > 0 and cpu_limit_m < cpu_request_m:
        raise kopf.PermanentError(
            "spec.inference.cpuLimit must be >= spec.inference.cpuRequest."
        )

    if cpu_request_m <= 0:
        cpu_request_m = max(CPU_REQUEST_MILLICORES, 1)
    if cpu_limit_m <= 0:
        cpu_limit_m = max(CPU_LIMIT_MILLICORES, cpu_request_m)
    if cpu_limit_m < cpu_request_m:
        cpu_limit_m = cpu_request_m

    max_cpu_per_container_m = max(MAX_CPU_PER_CONTAINER_MILLICORES, 1)
    if cpu_request_m > max_cpu_per_container_m:
        raise kopf.PermanentError(
            "spec.inference.cpuRequest exceeds max allowed per container: "
            f"{_format_cpu_millicores(max_cpu_per_container_m)}."
        )
    if cpu_limit_m > max_cpu_per_container_m:
        raise kopf.PermanentError(
            "spec.inference.cpuLimit exceeds max allowed per container: "
            f"{_format_cpu_millicores(max_cpu_per_container_m)}."
        )

    return {
        "accelerator": accelerator,
        "maxTokens": max_tokens,
        "dtype": dtype,
        "gpuMemoryUtilization": gpu_memory_utilization,
        "cpuRequestMillicores": cpu_request_m,
        "cpuLimitMillicores": cpu_limit_m,
    }


def _is_gpu_mode(spec: Dict[str, Any]) -> bool:
    return _normalized_inference(spec)["accelerator"] == "gpu"


def _should_enable_model_cache(spec: Dict[str, Any], inference: Dict[str, Any]) -> bool:
    if not MODEL_CACHE_PVC_NAME:
        return False
    if MODEL_CACHE_GPU_ONLY and inference["accelerator"] != "gpu":
        return False

    if MODEL_CACHE_NODE_NAME:
        node_name = str(spec.get("nodeName", "")).strip()
        if node_name and node_name != MODEL_CACHE_NODE_NAME:
            return False
    return True


def _set_failed_status(patch: kopf.Patch, message: str) -> None:
    patch.status["phase"] = "Failed"
    patch.status["readyReplicas"] = 0
    patch.status["message"] = message


def _cluster_stabilization_remaining_seconds() -> int:
    if CLUSTER_STABILIZATION_GRACE_SECONDS <= 0:
        return 0
    elapsed = time.monotonic() - CONTROLLER_STARTED_MONOTONIC
    return max(int(CLUSTER_STABILIZATION_GRACE_SECONDS - elapsed), 0)


def _is_transient_capacity_or_compatibility_message(message: str) -> bool:
    normalized = message.lower().strip()
    if not normalized:
        return False
    transient_fragments = (
        "insufficient gpu capacity",
        "insufficient cpu capacity",
        "no candidate gpu nodes found",
        "no candidate nodes found",
        "candidate nodes have no allocatable gpu",
        "candidate nodes have no allocatable cpu",
        "candidate nodes have no allocatable memory",
        "not ready/schedulable",
        "was not found in the cluster",
    )
    if any(fragment in normalized for fragment in transient_fragments):
        return True
    if (
        "no gpu-compatible nodes are available" in normalized
        and "missing=nvidia.com/gpu.compute" in normalized
    ):
        return True
    return False


def _defer_transient_guard_during_cluster_stabilization(
    *,
    patch: kopf.Patch,
    logger: logging.Logger,
    namespace: str,
    name: str,
    guard_message: str,
) -> bool:
    remaining = _cluster_stabilization_remaining_seconds()
    if remaining <= 0:
        return False
    if not _is_transient_capacity_or_compatibility_message(guard_message):
        return False

    patch.status["phase"] = "Pending"
    patch.status["readyReplicas"] = 0
    patch.status["message"] = (
        "Waiting for cluster recovery after controller start/reboot. "
        f"Retrying for up to {remaining}s before applying capacity guard. "
        f"Last check: {guard_message}"
    )
    logger.info(
        (
            "Deferred transient capacity/compatibility guard for %s/%s during "
            "cluster stabilization window (%ss remaining): %s"
        ),
        namespace,
        name,
        remaining,
        guard_message,
    )
    return True


def _auto_recovery_backoff_seconds(attempt: int) -> int:
    safe_attempt = max(int(attempt), 1)
    base = max(AUTO_RECOVERY_INITIAL_BACKOFF_SECONDS, 1)
    cap = max(AUTO_RECOVERY_MAX_BACKOFF_SECONDS, base)
    return min(base * (2 ** (safe_attempt - 1)), cap)


def _is_retryable_failed_message(message: str) -> bool:
    normalized = message.lower().strip()
    if not normalized:
        return False
    if normalized.startswith("circuit breaker:"):
        # Do not retry deterministic config/architecture failures.
        if "max_model_len" in normalized or "max-model-len" in normalized:
            return False
        if "illegal instruction" in normalized:
            return False
        return True
    if normalized.startswith("insufficient gpu capacity"):
        return True
    if normalized.startswith("insufficient cpu capacity"):
        return True
    if _is_transient_capacity_or_compatibility_message(normalized):
        return True
    return False


def _auto_recovery_cache_key(namespace: str, name: str) -> str:
    return f"{namespace}/{name}"


def _get_auto_recovery_state(namespace: str, name: str) -> Dict[str, Any]:
    key = _auto_recovery_cache_key(namespace, name)
    with AUTO_RECOVERY_STATE_LOCK:
        return dict(AUTO_RECOVERY_STATE.get(key, {}))


def _set_auto_recovery_state(
    namespace: str,
    name: str,
    *,
    attempts: int,
    next_retry_at: datetime,
    reason: str,
) -> None:
    key = _auto_recovery_cache_key(namespace, name)
    with AUTO_RECOVERY_STATE_LOCK:
        AUTO_RECOVERY_STATE[key] = {
            "attempts": max(int(attempts), 0),
            "next_retry_at": next_retry_at.astimezone(timezone.utc),
            "last_reason": reason.strip(),
        }


def _clear_auto_recovery_state(namespace: str, name: str) -> None:
    key = _auto_recovery_cache_key(namespace, name)
    with AUTO_RECOVERY_STATE_LOCK:
        AUTO_RECOVERY_STATE.pop(key, None)


def _maybe_auto_recover_paused_deployment(
    *,
    spec: Dict[str, Any],
    status: Dict[str, Any],
    patch: kopf.Patch,
    namespace: str,
    name: str,
    logger: logging.Logger,
) -> bool:
    if not AUTO_RECOVERY_ENABLED:
        return False

    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas <= 0:
        _clear_auto_recovery_state(namespace, name)
        return False

    deployment_replicas = _desired_deployment_replicas(
        namespace=namespace,
        llm_name=name,
        logger=logger,
    )
    if deployment_replicas > 0:
        _clear_auto_recovery_state(namespace, name)
        return False

    phase = str(status.get("phase", "")).strip()
    message = str(status.get("message", "")).strip()
    is_retryable_state = False
    reason_key = message
    if phase == "Failed":
        is_retryable_state = _is_retryable_failed_message(message)
    elif phase == "Pending" and (
        message.startswith("Waiting for readiness:")
        or message.startswith("Waiting for cluster recovery")
        or message.startswith("Auto-recovery attempt")
    ):
        # Covers situations when status is Pending but Deployment is still scaled to 0
        # after a previous guard failure (for example, temporary capacity shortage).
        is_retryable_state = True
        reason_key = "__pending_zero_reconcile__"
    if not is_retryable_state:
        _clear_auto_recovery_state(namespace, name)
        return False

    now = datetime.now(timezone.utc)
    state = _get_auto_recovery_state(namespace, name)
    last_reason = str(state.get("last_reason", "")).strip()
    attempts = int(state.get("attempts", 0) or 0)
    next_retry_at = state.get("next_retry_at")
    if isinstance(next_retry_at, datetime):
        if next_retry_at.tzinfo is None:
            next_retry_at = next_retry_at.replace(tzinfo=timezone.utc)
        else:
            next_retry_at = next_retry_at.astimezone(timezone.utc)
    else:
        next_retry_at = None

    if reason_key != last_reason:
        attempts = 0
        next_retry_at = None

    if next_retry_at is not None and now < next_retry_at:
        return False

    next_attempt = attempts + 1
    next_backoff_seconds = _auto_recovery_backoff_seconds(next_attempt)
    next_retry_at = now + timedelta(seconds=next_backoff_seconds)
    _set_auto_recovery_state(
        namespace,
        name,
        attempts=next_attempt,
        next_retry_at=next_retry_at,
        reason=reason_key[:1000],
    )
    patch.status["phase"] = "Pending"
    patch.status["readyReplicas"] = 0
    patch.status["message"] = (
        f"Auto-recovery attempt #{next_attempt}: reapplying deployment after failure. "
        f"If it fails again, next retry in {next_backoff_seconds}s."
    )
    logger.info(
        (
            "Auto-recovery triggered for %s/%s: attempt=%s, nextRetryIn=%ss, "
            "previousMessage=%s"
        ),
        namespace,
        name,
        next_attempt,
        next_backoff_seconds,
        message,
    )
    return True


def _max_model_len_validation_error(spec: Dict[str, Any]) -> Optional[str]:
    inference = _normalized_inference(spec)
    requested_max_model_len = int(inference["maxTokens"])
    model_name = str(spec.get("modelName", "")).strip()
    model_key = model_name.lower()

    if MODEL_MAX_MODEL_LEN_OVERRIDES and model_key not in MODEL_MAX_MODEL_LEN_OVERRIDES:
        supported = ", ".join(sorted(MODEL_MAX_MODEL_LEN_OVERRIDES.keys()))
        return (
            f"Unsupported model '{model_name}' for this controller build. "
            f"Allowed models: {supported}."
        )

    if requested_max_model_len > MAX_MODEL_LEN_HARD_LIMIT:
        return (
            "Invalid max_model_len: spec.inference.maxTokens="
            f"{requested_max_model_len} exceeds controller hard limit={MAX_MODEL_LEN_HARD_LIMIT}."
        )

    known_limit = MODEL_MAX_MODEL_LEN_OVERRIDES.get(model_key)
    if known_limit is not None and requested_max_model_len > known_limit:
        return (
            "Invalid max_model_len: spec.inference.maxTokens="
            f"{requested_max_model_len} exceeds known limit={known_limit} "
            f"for model '{model_name}'."
        )
    return None


def _parse_int_quantity(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return 0


def _parse_cpu_millicores(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip().lower()
    if not text:
        return 0
    try:
        if text.endswith("m"):
            return int(float(text[:-1]))
        return int(float(text) * 1000)
    except ValueError:
        return 0


def _parse_memory_bytes(value: Any) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text:
        return 0

    memory_units = {
        "ki": 1024**1,
        "mi": 1024**2,
        "gi": 1024**3,
        "ti": 1024**4,
        "pi": 1024**5,
        "ei": 1024**6,
        "k": 1000**1,
        "m": 1000**2,
        "g": 1000**3,
        "t": 1000**4,
        "p": 1000**5,
        "e": 1000**6,
    }

    if text[-1].isdigit():
        try:
            return int(float(text))
        except ValueError:
            return 0

    match = re.fullmatch(r"([0-9]*\.?[0-9]+)\s*([A-Za-z]+)", text)
    if not match:
        return 0

    raw_value, raw_unit = match.groups()
    unit = raw_unit.lower()
    multiplier = memory_units.get(unit)
    if multiplier is None:
        return 0

    try:
        return int(float(raw_value) * multiplier)
    except ValueError:
        return 0


def _memory_profile_for_spec(spec: Dict[str, Any], inference: Dict[str, Any]) -> Tuple[str, str]:
    raw_inference = spec.get("inference") or {}
    explicit_request = str(raw_inference.get("memoryRequest", "")).strip()
    explicit_limit = str(raw_inference.get("memoryLimit", "")).strip()

    explicit_request_bytes = _parse_memory_bytes(explicit_request) if explicit_request else 0
    explicit_limit_bytes = _parse_memory_bytes(explicit_limit) if explicit_limit else 0
    if explicit_request_bytes > 0:
        if explicit_limit_bytes <= 0:
            explicit_limit = explicit_request
        return explicit_request, explicit_limit

    model_key = str(spec.get("modelName", "")).strip().lower()

    if inference["accelerator"] == "gpu":
        base_request = GPU_MEMORY_REQUEST
        override = MODEL_GPU_MEMORY_REQUEST_OVERRIDES.get(model_key)
    else:
        base_request = CPU_MEMORY_REQUEST
        override = MODEL_CPU_MEMORY_REQUEST_OVERRIDES.get(model_key)

    if not override:
        # Keep memory request == limit to avoid node-level overcommit from request<limit.
        return base_request, base_request

    override_bytes = _parse_memory_bytes(override)
    if override_bytes <= 0:
        return base_request, base_request

    # For safety: schedule and runtime guard use the same memory value.
    return override, override


def _cpu_profile_for_spec(spec: Dict[str, Any], inference: Dict[str, Any]) -> Tuple[int, int]:
    raw_inference = spec.get("inference") or {}
    explicit_request = str(raw_inference.get("cpuRequest", "")).strip()
    explicit_limit = str(raw_inference.get("cpuLimit", "")).strip()

    explicit_request_m = _parse_cpu_millicores(explicit_request) if explicit_request else 0
    explicit_limit_m = _parse_cpu_millicores(explicit_limit) if explicit_limit else 0

    if explicit_request_m > 0:
        if explicit_limit_m <= 0:
            explicit_limit_m = explicit_request_m
        return explicit_request_m, max(explicit_limit_m, explicit_request_m)

    request_m = int(inference.get("cpuRequestMillicores") or CPU_REQUEST_MILLICORES)
    limit_m = int(inference.get("cpuLimitMillicores") or CPU_LIMIT_MILLICORES)
    if request_m <= 0:
        request_m = max(CPU_REQUEST_MILLICORES, 1)
    if limit_m <= 0:
        limit_m = max(CPU_LIMIT_MILLICORES, request_m)
    if limit_m < request_m:
        limit_m = request_m
    return request_m, limit_m


def _format_cpu_millicores(value: int) -> str:
    millicores = max(int(value), 1)
    if millicores % 1000 == 0:
        return str(millicores // 1000)
    return f"{millicores}m"


def _gpu_request_for_pod(pod: client.V1Pod) -> int:
    if not pod.spec or not pod.spec.containers:
        return 0
    total = 0
    for container in pod.spec.containers:
        resources = container.resources
        if not resources:
            continue
        requests = resources.requests or {}
        limits = resources.limits or {}
        qty = requests.get(GPU_RESOURCE, limits.get(GPU_RESOURCE))
        total += _parse_int_quantity(qty)
    return total


def _cpu_request_millicores_for_pod(pod: client.V1Pod) -> int:
    if not pod.spec or not pod.spec.containers:
        return 0
    total = 0
    for container in pod.spec.containers:
        resources = container.resources
        if not resources:
            continue
        requests = resources.requests or {}
        limits = resources.limits or {}
        qty = requests.get("cpu", limits.get("cpu"))
        total += _parse_cpu_millicores(qty)
    return total


def _memory_request_bytes_for_pod(pod: client.V1Pod) -> int:
    if not pod.spec or not pod.spec.containers:
        return 0
    total = 0
    for container in pod.spec.containers:
        resources = container.resources
        if not resources:
            continue
        requests = resources.requests or {}
        limits = resources.limits or {}
        qty = requests.get("memory", limits.get("memory"))
        total += _parse_memory_bytes(qty)
    return total


def _node_is_ready_and_schedulable(node: client.V1Node) -> Tuple[bool, str]:
    node_meta = node.metadata
    node_spec = node.spec
    node_status = node.status
    node_name = node_meta.name if node_meta and node_meta.name else "<unknown>"

    if node_meta is None or node_status is None:
        return False, "missing metadata/status"

    if node_spec is not None and bool(node_spec.unschedulable):
        return False, "unschedulable=true"

    ready_condition = None
    for condition in node_status.conditions or []:
        if str(condition.type or "").strip().lower() == "ready":
            ready_condition = condition
            break

    if ready_condition is None:
        return False, "ready condition is missing"

    if str(ready_condition.status or "").strip().lower() != "true":
        reason = str(ready_condition.reason or "").strip() or "NotReady"
        message = str(ready_condition.message or "").strip()
        if message:
            return False, f"{reason}: {message}"
        return False, reason

    return True, f"{node_name} is Ready"


def _selected_node_unavailability_error(spec: Dict[str, Any], logger: logging.Logger) -> Optional[str]:
    node_name = str(spec.get("nodeName") or "").strip()
    if not node_name:
        return None

    assert core_api is not None
    try:
        node = core_api.read_node(name=node_name)
    except ApiException as exc:
        if exc.status == 404:
            return f"Selected node '{node_name}' was not found in the cluster."
        logger.warning("Failed to read selected node %s: %s", node_name, exc)
        return None

    is_ready, reason = _node_is_ready_and_schedulable(node)
    if is_ready:
        return None
    return (
        f"Selected node '{node_name}' is not Ready/schedulable ({reason}). "
        "Controller will retry automatically when the node becomes Ready."
    )


def _candidate_nodes_for_placement(spec: Dict[str, Any], logger: logging.Logger) -> List[str]:
    assert core_api is not None
    node_name = spec.get("nodeName")
    if node_name:
        selected_node = str(node_name).strip()
        if not selected_node:
            return []
        try:
            node = core_api.read_node(name=selected_node)
        except ApiException as exc:
            if exc.status == 404:
                logger.warning("Selected node '%s' was not found.", selected_node)
                return []
            logger.warning("Failed to read selected node '%s': %s", selected_node, exc)
            return []

        is_ready, reason = _node_is_ready_and_schedulable(node)
        if not is_ready:
            logger.info(
                "Skipping selected node '%s' for placement because it is not Ready/schedulable: %s",
                selected_node,
                reason,
            )
            return []
        return [selected_node]

    node_selector = spec.get("nodeSelector")
    selector = ",".join(f"{k}={v}" for k, v in (node_selector or {}).items())
    try:
        nodes = core_api.list_node(label_selector=selector).items
    except ApiException as exc:
        logger.warning("Failed to list candidate nodes: %s", exc)
        return []

    result: List[str] = []
    for node in nodes:
        node_meta = node.metadata
        node_status = node.status
        if not node_meta or not node_status:
            continue
        is_ready, reason = _node_is_ready_and_schedulable(node)
        if not is_ready:
            logger.info(
                "Skipping node '%s' for placement because it is not Ready/schedulable: %s",
                node_meta.name,
                reason,
            )
            continue
        allocatable = node_status.allocatable or {}
        if _parse_cpu_millicores(allocatable.get("cpu")) > 0:
            result.append(node_meta.name)
    return result


def _candidate_nodes(spec: Dict[str, Any], logger: logging.Logger) -> List[str]:
    assert core_api is not None
    placement_nodes = _candidate_nodes_for_placement(spec, logger)
    if not placement_nodes:
        return []
    placement_set = set(placement_nodes)
    result: List[str] = []
    for node in core_api.list_node().items:
        node_meta = node.metadata
        node_status = node.status
        if not node_meta or not node_status:
            continue
        if node_meta.name not in placement_set:
            continue
        allocatable = node_status.allocatable or {}
        if _parse_int_quantity(allocatable.get(GPU_RESOURCE)) > 0:
            result.append(node_meta.name)
    return result


def _required_cpu_features_for_spec(spec: Dict[str, Any]) -> set[str]:
    model_key = str(spec.get("modelName", "")).strip().lower()
    default_features = _parse_feature_list(CPU_REQUIRED_FEATURES_DEFAULT)
    if model_key in CPU_REQUIRED_FEATURES_OVERRIDES:
        return set(CPU_REQUIRED_FEATURES_OVERRIDES[model_key])
    if "default" in CPU_REQUIRED_FEATURES_OVERRIDES:
        return set(CPU_REQUIRED_FEATURES_OVERRIDES["default"])
    return default_features


def _required_gpu_compute_capability_for_spec(spec: Dict[str, Any]) -> Tuple[int, int]:
    model_key = str(spec.get("modelName", "")).strip().lower()
    if model_key in GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES:
        return GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES[model_key]
    if "default" in GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES:
        return GPU_MIN_COMPUTE_CAPABILITY_OVERRIDES["default"]
    return GPU_MIN_COMPUTE_CAPABILITY_DEFAULT_PARSED


def _node_index_by_name(logger: logging.Logger) -> Dict[str, client.V1Node]:
    assert core_api is not None
    try:
        nodes = core_api.list_node().items
    except ApiException as exc:
        logger.warning("Failed to list nodes for compatibility guard: %s", exc)
        return {}
    result: Dict[str, client.V1Node] = {}
    for node in nodes:
        if node.metadata and node.metadata.name:
            result[node.metadata.name] = node
    return result


def _node_missing_cpu_features(node: client.V1Node, required_features: set[str]) -> set[str]:
    labels = (node.metadata.labels if node.metadata else {}) or {}
    prefix = CPU_FEATURE_LABEL_PREFIX.strip()
    missing: set[str] = set()

    for feature in required_features:
        normalized = feature.strip().lower()
        if not normalized:
            continue
        candidates = (
            f"{prefix}{normalized}",
            f"{prefix}{normalized.lower()}",
            f"{prefix}{normalized.upper()}",
        )
        satisfied = False
        for key in candidates:
            raw_value = labels.get(key)
            if raw_value is None:
                continue
            if str(raw_value).strip().lower() in {"true", "1", "yes", "on"}:
                satisfied = True
                break
        if not satisfied:
            missing.add(normalized)

    return missing


def _node_gpu_compute_capability(
    node: client.V1Node,
) -> Tuple[Optional[Tuple[int, int]], Optional[str]]:
    labels = (node.metadata.labels if node.metadata else {}) or {}
    major_raw = labels.get(GPU_COMPUTE_MAJOR_LABEL)
    minor_raw = labels.get(GPU_COMPUTE_MINOR_LABEL)

    if major_raw is None:
        return None, f"missing={GPU_COMPUTE_MAJOR_LABEL}"
    if minor_raw is None:
        return None, f"missing={GPU_COMPUTE_MINOR_LABEL}"

    try:
        major = int(str(major_raw).strip())
    except (TypeError, ValueError):
        return None, f"invalid={GPU_COMPUTE_MAJOR_LABEL}:{major_raw}"
    try:
        minor = int(str(minor_raw).strip())
    except (TypeError, ValueError):
        return None, f"invalid={GPU_COMPUTE_MINOR_LABEL}:{minor_raw}"

    if major < 0 or minor < 0:
        return None, f"invalid_compute_capability={major}.{minor}"
    return (major, minor), None


def _compute_capability_meets(actual: Tuple[int, int], required: Tuple[int, int]) -> bool:
    if actual[0] > required[0]:
        return True
    if actual[0] < required[0]:
        return False
    return actual[1] >= required[1]


def _cpu_compatibility_validation_error(spec: Dict[str, Any], logger: logging.Logger) -> Optional[str]:
    required_features = _required_cpu_features_for_spec(spec)
    if not required_features:
        return None

    candidate_node_names = _candidate_nodes_for_placement(spec, logger)
    if not candidate_node_names:
        selected_node_hint = _selected_node_unavailability_error(spec, logger)
        if selected_node_hint:
            return selected_node_hint
        return "No candidate nodes found for nodeName/nodeSelector."

    node_index = _node_index_by_name(logger)
    diagnostics: List[str] = []
    compatible_nodes: List[str] = []

    for node_name in candidate_node_names:
        node = node_index.get(node_name)
        if node is None:
            diagnostics.append(f"{node_name}:not-found")
            continue
        missing = _node_missing_cpu_features(node, required_features)
        if missing:
            diagnostics.append(f"{node_name}:missing={','.join(sorted(missing))}")
            continue
        compatible_nodes.append(node_name)

    if compatible_nodes:
        return None

    required_text = ",".join(sorted(required_features))
    diagnostics_text = "; ".join(diagnostics) if diagnostics else "no diagnostics available"
    node_name = str(spec.get("nodeName") or "").strip()
    if node_name:
        return (
            f"Selected node '{node_name}' is not CPU-compatible. "
            f"Required CPU features: {required_text}. "
            f"Diagnostics: {diagnostics_text}."
        )
    return (
        "No CPU-compatible nodes are available for this deployment. "
        f"Required CPU features: {required_text}. "
        f"Diagnostics: {diagnostics_text}."
    )


def _gpu_compatibility_validation_error(spec: Dict[str, Any], logger: logging.Logger) -> Optional[str]:
    required_capability = _required_gpu_compute_capability_for_spec(spec)
    if required_capability <= (0, 0):
        return None

    candidate_node_names = _candidate_nodes(spec, logger)
    if not candidate_node_names:
        selected_node_hint = _selected_node_unavailability_error(spec, logger)
        if selected_node_hint:
            return selected_node_hint
        return (
            "No candidate GPU nodes found for nodeName/nodeSelector. "
            f"Required minimum CUDA compute capability: "
            f"{_format_compute_capability(required_capability)}."
        )

    node_index = _node_index_by_name(logger)
    diagnostics: List[str] = []
    compatible_nodes: List[str] = []

    for node_name in candidate_node_names:
        node = node_index.get(node_name)
        if node is None:
            diagnostics.append(f"{node_name}:not-found")
            continue
        capability, issue = _node_gpu_compute_capability(node)
        if capability is None:
            diagnostics.append(f"{node_name}:{issue or 'unknown-label-error'}")
            continue
        if not _compute_capability_meets(capability, required_capability):
            diagnostics.append(
                f"{node_name}:cc={_format_compute_capability(capability)}<required="
                f"{_format_compute_capability(required_capability)}"
            )
            continue
        compatible_nodes.append(node_name)

    if compatible_nodes:
        return None

    required_text = _format_compute_capability(required_capability)
    diagnostics_text = "; ".join(diagnostics) if diagnostics else "no diagnostics available"
    node_name = str(spec.get("nodeName") or "").strip()
    if node_name:
        return (
            f"Selected node '{node_name}' is not GPU-compatible. "
            f"Required minimum CUDA compute capability: {required_text}. "
            f"Diagnostics: {diagnostics_text}."
        )
    return (
        "No GPU-compatible nodes are available for this deployment. "
        f"Required minimum CUDA compute capability: {required_text}. "
        f"Diagnostics: {diagnostics_text}. "
        "Tip: enable GPU Feature Discovery labels "
        f"'{GPU_COMPUTE_MAJOR_LABEL}' and '{GPU_COMPUTE_MINOR_LABEL}'."
    )


def _compatibility_validation_error(spec: Dict[str, Any], logger: logging.Logger) -> Optional[str]:
    inference = _normalized_inference(spec)
    if inference["accelerator"] == "gpu":
        return _gpu_compatibility_validation_error(spec, logger)
    return _cpu_compatibility_validation_error(spec, logger)


def _available_gpu_replicas(
    *, spec: Dict[str, Any], namespace: str, llm_name: str, logger: logging.Logger
) -> Tuple[int, str]:
    assert core_api is not None
    nodes = _candidate_nodes(spec, logger)
    if not nodes:
        selected_node_hint = _selected_node_unavailability_error(spec, logger)
        if selected_node_hint:
            return 0, selected_node_hint
        return 0, "No candidate GPU nodes found for nodeName/nodeSelector."

    node_set = set(nodes)
    node_capacity: Dict[str, int] = {node: 0 for node in nodes}
    for node in core_api.list_node().items:
        if not node.metadata or not node.status:
            continue
        node_name = node.metadata.name
        if node_name not in node_set:
            continue
        allocatable = node.status.allocatable or {}
        node_capacity[node_name] = _parse_int_quantity(allocatable.get(GPU_RESOURCE))

    total_capacity = sum(node_capacity.values())
    if total_capacity <= 0:
        return 0, "Candidate nodes have no allocatable GPU devices."

    used_by_others = 0
    pods = core_api.list_pod_for_all_namespaces().items
    for pod in pods:
        if not pod.spec:
            continue
        pod_node = pod.spec.node_name
        if pod_node not in node_set:
            continue
        phase = (pod.status.phase if pod.status else None) or ""
        if phase in ("Succeeded", "Failed"):
            continue
        is_own = (
            pod.metadata is not None
            and pod.metadata.namespace == namespace
            and (pod.metadata.labels or {}).get("llm.platform/name") == llm_name
        )
        if is_own:
            continue
        used_by_others += _gpu_request_for_pod(pod)

    available = max(total_capacity - used_by_others, 0)
    details = (
        f"candidateNodes={','.join(nodes)}, totalCapacity={total_capacity}, "
        f"usedByOthers={used_by_others}, available={available}"
    )
    return available, details


def _available_cpu_replicas(
    *, spec: Dict[str, Any], namespace: str, llm_name: str, logger: logging.Logger
) -> Tuple[int, str]:
    assert core_api is not None
    inference = _normalized_inference(spec)
    nodes = _candidate_nodes_for_placement(spec, logger)
    if not nodes:
        selected_node_hint = _selected_node_unavailability_error(spec, logger)
        if selected_node_hint:
            return 0, selected_node_hint
        return 0, "No candidate nodes found for nodeName/nodeSelector."

    node_set = set(nodes)
    node_capacity_m: Dict[str, int] = {node: 0 for node in nodes}
    node_capacity_mem_bytes: Dict[str, int] = {node: 0 for node in nodes}
    for node in core_api.list_node().items:
        if not node.metadata or not node.status:
            continue
        node_name = node.metadata.name
        if node_name not in node_set:
            continue
        allocatable = node.status.allocatable or {}
        node_capacity_m[node_name] = _parse_cpu_millicores(allocatable.get("cpu"))
        node_capacity_mem_bytes[node_name] = _parse_memory_bytes(allocatable.get("memory"))

    total_capacity_m = sum(node_capacity_m.values())
    if total_capacity_m <= 0:
        return 0, "Candidate nodes have no allocatable CPU."
    total_capacity_mem_bytes = sum(node_capacity_mem_bytes.values())
    if total_capacity_mem_bytes <= 0:
        return 0, "Candidate nodes have no allocatable memory."

    used_by_others_m = 0
    used_by_others_mem_bytes = 0
    for pod in core_api.list_pod_for_all_namespaces().items:
        if not pod.spec:
            continue
        pod_node = pod.spec.node_name
        if pod_node not in node_set:
            continue
        phase = (pod.status.phase if pod.status else None) or ""
        if phase in ("Succeeded", "Failed"):
            continue
        is_own = (
            pod.metadata is not None
            and pod.metadata.namespace == namespace
            and (pod.metadata.labels or {}).get("llm.platform/name") == llm_name
        )
        if is_own:
            continue
        used_by_others_m += _cpu_request_millicores_for_pod(pod)
        used_by_others_mem_bytes += _memory_request_bytes_for_pod(pod)

    available_m = max(total_capacity_m - used_by_others_m, 0)
    available_mem_bytes = max(total_capacity_mem_bytes - used_by_others_mem_bytes, 0)
    requested_m, _ = _cpu_profile_for_spec(spec, inference)
    requested_m = max(requested_m, 1)
    requested_memory, _ = _memory_profile_for_spec(spec, inference)
    requested_mem_bytes = max(_parse_memory_bytes(requested_memory), 1)

    available_replicas_by_cpu = available_m // requested_m
    available_replicas_by_memory = available_mem_bytes // requested_mem_bytes
    available_replicas = min(available_replicas_by_cpu, available_replicas_by_memory)
    details = (
        f"candidateNodes={','.join(nodes)}, totalCapacityMillicores={total_capacity_m}, "
        f"usedByOthersMillicores={used_by_others_m}, availableMillicores={available_m}, "
        f"requestedPerReplicaMillicores={requested_m}, "
        f"totalCapacityMemoryBytes={total_capacity_mem_bytes}, "
        f"usedByOthersMemoryBytes={used_by_others_mem_bytes}, "
        f"availableMemoryBytes={available_mem_bytes}, "
        f"requestedPerReplicaMemoryBytes={requested_mem_bytes}"
    )
    return available_replicas, details


def _matches_admission_failure(status: Optional[client.V1PodStatus]) -> bool:
    if not status:
        return False
    reason = (status.reason or "").lower()
    message = (status.message or "").lower()
    if reason in ADMISSION_ERROR_REASONS_LOWER:
        return True
    return any(adm_reason in message for adm_reason in ADMISSION_ERROR_REASONS_LOWER)


def _recent_admission_failures(namespace: str, llm_name: str) -> int:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items

    failures = 0
    for pod in pods:
        status = pod.status
        if not _matches_admission_failure(status):
            continue
        created = pod.metadata.creation_timestamp if pod.metadata else None
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        if age_seconds <= FAILED_POD_WINDOW_SECONDS:
            failures += 1
    return failures


def _container_failure_count_by_exit_code(
    container_status: client.V1ContainerStatus, exit_code: int
) -> int:
    current_terminated = container_status.state.terminated if container_status.state else None
    last_terminated = container_status.last_state.terminated if container_status.last_state else None
    if current_terminated and current_terminated.exit_code == exit_code:
        return max(int(container_status.restart_count or 1), 1)
    if last_terminated and last_terminated.exit_code == exit_code:
        return max(int(container_status.restart_count or 1), 1)
    return 0


def _pod_failure_count_by_exit_code(status: Optional[client.V1PodStatus], exit_code: int) -> int:
    if not status:
        return 0
    failures = 0
    for container_status in status.container_statuses or []:
        failures += _container_failure_count_by_exit_code(container_status, exit_code)
    return failures


def _pod_has_exit_code(status: Optional[client.V1PodStatus], exit_code: int) -> bool:
    return _pod_failure_count_by_exit_code(status, exit_code) > 0


def _pod_is_crashloop(status: Optional[client.V1PodStatus]) -> bool:
    if not status:
        return False
    for container_status in status.container_statuses or []:
        waiting = container_status.state.waiting if container_status.state else None
        if waiting and (waiting.reason or "") == "CrashLoopBackOff":
            return True
    return False


def _pod_runtime_restart_failure_count(status: Optional[client.V1PodStatus]) -> int:
    if not status:
        return 0

    failures = 0
    for container_status in status.container_statuses or []:
        restart_count = int(container_status.restart_count or 0)
        waiting = container_status.state.waiting if container_status.state else None
        current_terminated = container_status.state.terminated if container_status.state else None
        last_terminated = container_status.last_state.terminated if container_status.last_state else None

        matched = False
        if waiting and (waiting.reason or "") == "CrashLoopBackOff":
            matched = True

        for terminated in (current_terminated, last_terminated):
            if not terminated:
                continue
            reason = str(terminated.reason or "").strip().lower()
            if reason == "oomkilled":
                matched = True
                break
            if int(terminated.exit_code or -1) in RUNTIME_RESTART_EXIT_CODES:
                matched = True
                break

        if matched:
            failures += max(restart_count, 1)

    return failures


def _recent_runtime_restart_failures(namespace: str, llm_name: str) -> Tuple[int, List[str]]:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items

    failures = 0
    impacted_pods: List[str] = []
    for pod in pods:
        if not pod.metadata:
            continue
        created = pod.metadata.creation_timestamp
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        if age_seconds > RUNTIME_RESTART_WINDOW_SECONDS:
            continue
        if age_seconds < RUNTIME_RESTART_MIN_POD_AGE_SECONDS:
            # Ignore fresh pods to avoid tripping circuit breaker during
            # transient startup turbulence right after node/cluster reboot.
            continue
        pod_failures = _pod_runtime_restart_failure_count(pod.status)
        if pod_failures <= 0:
            continue
        failures += pod_failures
        impacted_pods.append(pod.metadata.name)

    return failures, sorted(set(impacted_pods))


def _recent_exit_code_failures(
    namespace: str, llm_name: str, *, exit_code: int, window_seconds: int
) -> Tuple[int, List[str]]:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items

    failures = 0
    impacted_pods: List[str] = []
    for pod in pods:
        if not pod.metadata:
            continue
        created = pod.metadata.creation_timestamp
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        if age_seconds > window_seconds:
            continue
        pod_failures = _pod_failure_count_by_exit_code(pod.status, exit_code)
        if pod_failures <= 0:
            continue
        failures += pod_failures
        impacted_pods.append(pod.metadata.name)

    return failures, sorted(set(impacted_pods))


def _iter_termination_texts(status: Optional[client.V1PodStatus]) -> Iterable[str]:
    if not status:
        return

    if status.reason:
        yield status.reason
    if status.message:
        yield status.message

    for container_status in status.container_statuses or []:
        current_terminated = container_status.state.terminated if container_status.state else None
        last_terminated = container_status.last_state.terminated if container_status.last_state else None
        for terminated in (current_terminated, last_terminated):
            if not terminated:
                continue
            if terminated.reason:
                yield terminated.reason
            if terminated.message:
                yield terminated.message


def _matches_max_model_len_failure(status: Optional[client.V1PodStatus]) -> bool:
    for text in _iter_termination_texts(status):
        normalized = text.lower()
        if "max_model_len" not in normalized and "max-model-len" not in normalized:
            continue
        if any(pattern.search(text) for pattern in MAX_MODEL_LEN_ERROR_PATTERNS):
            return True
    return False


def _recent_max_model_len_failures(namespace: str, llm_name: str) -> Tuple[int, List[str]]:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items

    failures = 0
    impacted_pods: List[str] = []
    for pod in pods:
        if not pod.metadata:
            continue
        created = pod.metadata.creation_timestamp
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        if age_seconds > MAX_MODEL_LEN_WINDOW_SECONDS:
            continue
        if not _matches_max_model_len_failure(pod.status):
            continue
        failures += 1
        impacted_pods.append(pod.metadata.name)

    return failures, sorted(set(impacted_pods))


def _scale_deployment(namespace: str, llm_name: str, replicas: int, logger: logging.Logger) -> None:
    assert apps_api is not None
    deployment_name, _ = _resource_names(llm_name)
    body = {"spec": {"replicas": int(replicas)}}
    try:
        apps_api.patch_namespaced_deployment_scale(
            name=deployment_name,
            namespace=namespace,
            body=body,
        )
        logger.info("Scaled Deployment %s/%s to replicas=%s.", namespace, deployment_name, replicas)
    except ApiException as exc:
        if exc.status == 404:
            return
        raise


def _cleanup_failed_pods(
    *,
    namespace: str,
    llm_name: str,
    logger: logging.Logger,
    matcher: Callable[[Optional[client.V1PodStatus]], bool],
    include_crashloop: bool = False,
) -> None:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items
    for pod in pods:
        if not pod.metadata or not pod.status:
            continue
        phase = (pod.status.phase or "").strip()
        if phase != "Failed" and not (include_crashloop and _pod_is_crashloop(pod.status)):
            continue
        if not matcher(pod.status):
            continue
        try:
            core_api.delete_namespaced_pod(name=pod.metadata.name, namespace=namespace)
            logger.info("Deleted failed pod %s/%s after circuit-breaker trip.", namespace, pod.metadata.name)
        except ApiException as exc:
            if exc.status == 404:
                continue
            raise


def _cleanup_failed_admission_pods(namespace: str, llm_name: str, logger: logging.Logger) -> None:
    _cleanup_failed_pods(
        namespace=namespace,
        llm_name=llm_name,
        logger=logger,
        matcher=_matches_admission_failure,
    )


def _cleanup_failed_illegal_instruction_pods(
    namespace: str, llm_name: str, logger: logging.Logger
) -> None:
    _cleanup_failed_pods(
        namespace=namespace,
        llm_name=llm_name,
        logger=logger,
        matcher=lambda status: _pod_has_exit_code(status, ILLEGAL_INSTRUCTION_EXIT_CODE),
        include_crashloop=True,
    )


def _cleanup_failed_max_model_len_pods(namespace: str, llm_name: str, logger: logging.Logger) -> None:
    _cleanup_failed_pods(
        namespace=namespace,
        llm_name=llm_name,
        logger=logger,
        matcher=_matches_max_model_len_failure,
        include_crashloop=True,
    )


def _matches_runtime_restart_failure(status: Optional[client.V1PodStatus]) -> bool:
    return _pod_runtime_restart_failure_count(status) > 0


def _cleanup_runtime_restart_pods(namespace: str, llm_name: str, logger: logging.Logger) -> None:
    _cleanup_failed_pods(
        namespace=namespace,
        llm_name=llm_name,
        logger=logger,
        matcher=_matches_runtime_restart_failure,
        include_crashloop=True,
    )


def _pod_is_status_unknown(status: Optional[client.V1PodStatus]) -> bool:
    if not status:
        return False
    phase = str(status.phase or "").strip()
    if phase == "Unknown":
        return True
    reason = str(status.reason or "").strip()
    if reason == "ContainerStatusUnknown":
        return True
    for container_status in status.container_statuses or []:
        waiting = container_status.state.waiting if container_status.state else None
        if waiting and (waiting.reason or "") == "ContainerStatusUnknown":
            return True
    return False


def _cleanup_terminal_and_unknown_pods(namespace: str, llm_name: str, logger: logging.Logger) -> None:
    assert core_api is not None
    selector = f"llm.platform/name={llm_name},llm.platform/component=inference"
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace, label_selector=selector).items
    for pod in pods:
        if not pod.metadata or not pod.status:
            continue
        created = pod.metadata.creation_timestamp
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        phase = str(pod.status.phase or "").strip()

        should_delete = False
        delete_reason = ""
        if phase in {"Succeeded"} and age_seconds >= TERMINAL_POD_CLEANUP_GRACE_SECONDS:
            should_delete = True
            delete_reason = f"phase={phase}"
        elif (
            phase == "Failed"
            and _matches_admission_failure(pod.status)
            and age_seconds >= TERMINAL_POD_CLEANUP_GRACE_SECONDS
        ):
            should_delete = True
            delete_reason = "stale admission failure"
        elif _pod_is_status_unknown(pod.status) and age_seconds >= STATUS_UNKNOWN_POD_CLEANUP_GRACE_SECONDS:
            should_delete = True
            delete_reason = "status=ContainerStatusUnknown"

        if not should_delete:
            continue

        try:
            core_api.delete_namespaced_pod(name=pod.metadata.name, namespace=namespace)
            logger.info(
                "Deleted stale pod %s/%s during timer cleanup (%s, age=%.1fs).",
                namespace,
                pod.metadata.name,
                delete_reason,
                age_seconds,
            )
        except ApiException as exc:
            if exc.status == 404:
                continue
            raise


def _cleanup_stale_diagnostic_pods(namespace: str, logger: logging.Logger) -> None:
    if not DIAGNOSTIC_POD_CLEANUP_ENABLED or not DIAGNOSTIC_POD_NAME_PREFIXES:
        return

    assert core_api is not None
    now = datetime.now(timezone.utc)
    pods = core_api.list_namespaced_pod(namespace=namespace).items
    for pod in pods:
        if not pod.metadata:
            continue
        pod_name = pod.metadata.name or ""
        if not any(pod_name.startswith(prefix) for prefix in DIAGNOSTIC_POD_NAME_PREFIXES):
            continue

        created = pod.metadata.creation_timestamp
        if created is None:
            continue
        age_seconds = (now - created).total_seconds()
        if age_seconds < DIAGNOSTIC_POD_CLEANUP_GRACE_SECONDS:
            continue

        phase = str((pod.status.phase if pod.status else "") or "").strip()
        if phase not in {"Pending", "Succeeded", "Failed", "Unknown"}:
            continue

        try:
            core_api.delete_namespaced_pod(name=pod_name, namespace=namespace)
            logger.info(
                "Deleted stale diagnostic pod %s/%s during timer cleanup "
                "(phase=%s, age=%.1fs).",
                namespace,
                pod_name,
                phase or "unknown",
                age_seconds,
            )
        except ApiException as exc:
            if exc.status == 404:
                continue
            raise


def _trip_max_model_len_config_guard(
    *,
    spec: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    message = _max_model_len_validation_error(spec)
    if not message:
        return False
    logger.error("Max model len validation failed for %s/%s: %s", namespace, name, message)
    _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
    _set_failed_status(
        patch,
        f"{message} Deployment scaled to 0. Decrease spec.inference.maxTokens and retry.",
    )
    return True


def _trip_max_model_len_runtime_circuit_breaker(
    *,
    spec: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas <= 0:
        return False

    failures, impacted_pods = _recent_max_model_len_failures(namespace=namespace, llm_name=name)
    if failures < MAX_MODEL_LEN_CIRCUIT_BREAKER_THRESHOLD:
        return False

    logger.error(
        (
            "max_model_len circuit breaker tripped for %s/%s: failures=%s, pods=%s, "
            "window=%ss. Scaling Deployment to 0."
        ),
        namespace,
        name,
        failures,
        ",".join(impacted_pods) or "-",
        MAX_MODEL_LEN_WINDOW_SECONDS,
    )
    _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
    _cleanup_failed_max_model_len_pods(namespace=namespace, llm_name=name, logger=logger)
    _set_failed_status(
        patch,
        (
            "Circuit breaker: detected runtime max_model_len validation failures "
            f"({failures} pod events in {MAX_MODEL_LEN_WINDOW_SECONDS}s). "
            "Deployment scaled to 0. Decrease spec.inference.maxTokens."
        ),
    )
    return True


def _trip_illegal_instruction_circuit_breaker(
    *,
    spec: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas <= 0:
        return False

    failures, impacted_pods = _recent_exit_code_failures(
        namespace=namespace,
        llm_name=name,
        exit_code=ILLEGAL_INSTRUCTION_EXIT_CODE,
        window_seconds=ILLEGAL_INSTRUCTION_WINDOW_SECONDS,
    )
    if failures < ILLEGAL_INSTRUCTION_CIRCUIT_BREAKER_THRESHOLD:
        return False

    logger.error(
        (
            "Illegal-instruction circuit breaker tripped for %s/%s: exitCode=%s, failures=%s, "
            "pods=%s, window=%ss. Scaling Deployment to 0."
        ),
        namespace,
        name,
        ILLEGAL_INSTRUCTION_EXIT_CODE,
        failures,
        ",".join(impacted_pods) or "-",
        ILLEGAL_INSTRUCTION_WINDOW_SECONDS,
    )
    _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
    _cleanup_failed_illegal_instruction_pods(namespace=namespace, llm_name=name, logger=logger)
    _set_failed_status(
        patch,
        (
            "Circuit breaker: pod crashed with illegal instruction "
            f"(exit code {ILLEGAL_INSTRUCTION_EXIT_CODE}) {failures} times in "
            f"last {ILLEGAL_INSTRUCTION_WINDOW_SECONDS}s. Deployment scaled to 0."
        ),
    )
    return True


def _trip_runtime_restart_circuit_breaker(
    *,
    spec: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas <= 0:
        return False

    failures, impacted_pods = _recent_runtime_restart_failures(namespace=namespace, llm_name=name)
    if failures < RUNTIME_RESTART_CIRCUIT_BREAKER_THRESHOLD:
        return False

    logger.error(
        (
            "Runtime-restart circuit breaker tripped for %s/%s: failures=%s, pods=%s, "
            "window=%ss, minPodAge=%ss, trackedExitCodes=%s. Scaling Deployment to 0."
        ),
        namespace,
        name,
        failures,
        ",".join(impacted_pods) or "-",
        RUNTIME_RESTART_WINDOW_SECONDS,
        RUNTIME_RESTART_MIN_POD_AGE_SECONDS,
        ",".join(str(code) for code in sorted(RUNTIME_RESTART_EXIT_CODES)),
    )
    _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
    _cleanup_runtime_restart_pods(namespace=namespace, llm_name=name, logger=logger)
    _set_failed_status(
        patch,
        (
            "Circuit breaker: detected runtime restart loop "
            f"({failures} restart events in {RUNTIME_RESTART_WINDOW_SECONDS}s, "
            f"tracked exit codes={','.join(str(code) for code in sorted(RUNTIME_RESTART_EXIT_CODES))}). "
            "Deployment scaled to 0. Tune dtype/maxTokens/resources and redeploy."
        ),
    )
    return True


def _trip_admission_circuit_breaker(
    *,
    spec: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas <= 0:
        return False

    failures = _recent_admission_failures(namespace=namespace, llm_name=name)
    if failures < FAILED_POD_CIRCUIT_BREAKER_THRESHOLD:
        return False

    remaining = _cluster_stabilization_remaining_seconds()
    if remaining > 0:
        patch.status["phase"] = "Pending"
        patch.status["readyReplicas"] = 0
        patch.status["message"] = (
            "Waiting for cluster recovery after controller start/reboot. "
            f"Observed {failures} transient admission failures, but circuit breaker "
            f"is deferred for {remaining}s while node/device-plugin state stabilizes."
        )
        logger.warning(
            (
                "Admission circuit breaker deferred for %s/%s during cluster "
                "stabilization window: failures=%s, remaining=%ss."
            ),
            namespace,
            name,
            failures,
            remaining,
        )
        return True

    logger.error(
        (
            "Admission circuit breaker tripped for %s/%s: %s pods with reason=%s "
            "within last %ss. Scaling Deployment to 0."
        ),
        namespace,
        name,
        failures,
        ",".join(ADMISSION_ERROR_REASONS),
        FAILED_POD_WINDOW_SECONDS,
    )
    _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
    _cleanup_failed_admission_pods(namespace=namespace, llm_name=name, logger=logger)
    _set_failed_status(
        patch,
        f"Circuit breaker: {failures} pods failed with one of [{','.join(ADMISSION_ERROR_REASONS)}] "
        f"in last {FAILED_POD_WINDOW_SECONDS}s. Deployment scaled to 0.",
    )
    return True


def _deployment_manifest(
    *,
    name: str,
    namespace: str,
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    owner_ref: Dict[str, Any],
) -> Dict[str, Any]:
    inference = _normalized_inference(spec)
    model_name = str(spec["modelName"])
    runtime_image = VLLM_IMAGE if inference["accelerator"] == "gpu" else VLLM_CPU_IMAGE
    labels = _labels(name, spec, meta)
    annotations = _build_annotations(namespace, spec)
    placement = _pod_placement(spec)
    deployment_name, _ = _resource_names(name)
    selector_labels = {
        "llm.platform/name": name,
        "llm.platform/component": "inference",
    }

    args: List[str] = [
        "--host",
        "0.0.0.0",
        "--port",
        str(VLLM_PORT),
        "--model",
        model_name,
        "--revision",
        str(spec["modelVersion"]),
        "--dtype",
        str(inference["dtype"]),
        "--max-model-len",
        str(inference["maxTokens"]),
    ]
    if inference["accelerator"] == "gpu":
        args.extend(["--gpu-memory-utilization", str(inference["gpuMemoryUtilization"])])

    memory_request, memory_limit = _memory_profile_for_spec(spec, inference)
    cpu_request_m, cpu_limit_m = _cpu_profile_for_spec(spec, inference)

    resource_requests: Dict[str, str] = {
        "cpu": _format_cpu_millicores(cpu_request_m),
        "memory": memory_request,
    }
    resource_limits: Dict[str, str] = {
        "cpu": _format_cpu_millicores(cpu_limit_m),
        "memory": memory_limit,
    }
    if inference["accelerator"] == "gpu":
        resource_requests[GPU_RESOURCE] = "1"
        resource_limits[GPU_RESOURCE] = "1"

    cache_enabled = _should_enable_model_cache(spec, inference)
    cache_mount_path = MODEL_CACHE_MOUNT_PATH or "/model-cache"
    minio_prefetch_enabled = (
        cache_enabled
        and MINIO_MODEL_CACHE_ENABLED
        and bool(MINIO_MODEL_CACHE_ENDPOINT)
        and bool(MINIO_MODEL_CACHE_BUCKET)
        and bool(MINIO_MODEL_CACHE_PREFETCH_IMAGE)
        and bool(MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_NAME)
        and bool(MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_KEY)
        and bool(MINIO_MODEL_CACHE_SECRET_KEY_SECRET_NAME)
        and bool(MINIO_MODEL_CACHE_SECRET_KEY_SECRET_KEY)
    )

    container_env: List[Dict[str, Any]] = [
        {
            "name": "LLM_MODEL_NAME",
            "value": model_name,
        },
        {
            "name": "LLM_MODEL_VERSION",
            "value": str(spec["modelVersion"]),
        },
        {
            "name": "LLM_MAX_TOKENS",
            "value": str(inference["maxTokens"]),
        },
        {
            "name": "LLM_DTYPE",
            "value": str(inference["dtype"]),
        },
        {
            "name": "LLM_INFERENCE_ACCELERATOR",
            "value": str(inference["accelerator"]),
        },
        {
            "name": "LLM_GPU_MEMORY_UTILIZATION",
            "value": str(inference["gpuMemoryUtilization"]),
        },
        {
            "name": "LLM_CLUSTER_ID",
            "value": str(spec["clusterId"]),
        },
    ]
    if inference["accelerator"] == "cpu" and VLLM_CPU_KVCACHE_SPACE:
        container_env.append(
            {
                "name": "VLLM_CPU_KVCACHE_SPACE",
                "value": VLLM_CPU_KVCACHE_SPACE,
            }
        )
    if HF_TOKEN_SECRET_NAME:
        token_secret_ref = {
            "name": HF_TOKEN_SECRET_NAME,
            "key": HF_TOKEN_SECRET_KEY,
            "optional": True,
        }
        container_env.extend(
            [
                {
                    "name": "HF_TOKEN",
                    "valueFrom": {"secretKeyRef": token_secret_ref},
                },
                {
                    "name": "HUGGING_FACE_HUB_TOKEN",
                    "valueFrom": {"secretKeyRef": token_secret_ref},
                },
            ]
        )

    container_spec: Dict[str, Any] = {
        "name": "vllm",
        "image": runtime_image,
        "imagePullPolicy": "IfNotPresent",
        "args": args,
        "ports": [
            {
                "containerPort": VLLM_PORT,
                "name": "http",
            }
        ],
        "resources": {
            "requests": resource_requests,
            "limits": resource_limits,
        },
        "env": container_env,
        "readinessProbe": {
            "httpGet": {"path": "/health", "port": VLLM_PORT},
            "initialDelaySeconds": 20,
            "periodSeconds": 10,
            "failureThreshold": 12,
            "timeoutSeconds": 2,
        },
        "livenessProbe": {
            "httpGet": {"path": "/health", "port": VLLM_PORT},
            "initialDelaySeconds": 90,
            "periodSeconds": 20,
            "failureThreshold": 3,
            "timeoutSeconds": 2,
        },
        "startupProbe": {
            "httpGet": {"path": "/health", "port": VLLM_PORT},
            "periodSeconds": max(STARTUP_PROBE_PERIOD_SECONDS, 1),
            "failureThreshold": max(STARTUP_PROBE_FAILURE_THRESHOLD, 1),
            "timeoutSeconds": max(STARTUP_PROBE_TIMEOUT_SECONDS, 1),
        },
        # Needed so status.lastState.terminated.message contains runtime
        # traceback/errors (for circuit breakers on vLLM startup failures).
        "terminationMessagePolicy": "FallbackToLogsOnError",
    }

    pod_spec: Dict[str, Any] = {
        **placement,
        "containers": [container_spec],
    }

    if cache_enabled:
        container_env.extend(
            [
                {"name": "HF_HOME", "value": cache_mount_path},
                {"name": "TRANSFORMERS_CACHE", "value": cache_mount_path},
                {"name": "HUGGINGFACE_HUB_CACHE", "value": cache_mount_path},
            ]
        )
        container_spec["volumeMounts"] = [
            {
                "name": MODEL_CACHE_VOLUME_NAME,
                "mountPath": cache_mount_path,
            }
        ]
        pod_spec["volumes"] = [
            {
                "name": MODEL_CACHE_VOLUME_NAME,
                "persistentVolumeClaim": {
                    "claimName": MODEL_CACHE_PVC_NAME,
                },
            }
        ]

        if minio_prefetch_enabled:
            model_cache_key = _sanitize_model_cache_key_segment(
                model_name.replace("/", "--"),
                fallback="model",
            )
            revision_cache_key = _sanitize_model_cache_key_segment(
                spec.get("modelVersion"),
                fallback="latest",
            )
            prefix_parts: List[str] = []
            if MINIO_MODEL_CACHE_PREFIX:
                prefix_parts.append(MINIO_MODEL_CACHE_PREFIX)
            prefix_parts.extend([model_cache_key, revision_cache_key])
            minio_cache_prefix = "/".join(prefix_parts)
            global_prefix_parts: List[str] = []
            if MINIO_MODEL_CACHE_PREFIX:
                global_prefix_parts.append(MINIO_MODEL_CACHE_PREFIX)
            global_prefix_parts.append("_global")
            minio_global_cache_prefix = "/".join(global_prefix_parts)
            hf_model_cache_dir = f"{minio_global_cache_prefix}/models--{model_name.replace('/', '--')}"
            minio_scheme = "https" if MINIO_MODEL_CACHE_USE_TLS else "http"
            strict_mode = "1" if MINIO_MODEL_CACHE_STRICT else "0"
            prefetch_script = f"""
set -eu
echo "[minio-prefetch] endpoint={MINIO_MODEL_CACHE_ENDPOINT} bucket={MINIO_MODEL_CACHE_BUCKET} prefix={minio_cache_prefix}"
mc alias set cache "{minio_scheme}://{MINIO_MODEL_CACHE_ENDPOINT}" "$MINIO_ACCESS_KEY" "$MINIO_SECRET_KEY"
if mc mirror --overwrite "cache/{MINIO_MODEL_CACHE_BUCKET}/{minio_cache_prefix}" "{cache_mount_path}"; then
  echo "[minio-prefetch] cache sync completed"
else
  echo "[minio-prefetch] model-specific prefix not found, trying shared model cache dir"
  if mc mirror --overwrite "cache/{MINIO_MODEL_CACHE_BUCKET}/{hf_model_cache_dir}" "{cache_mount_path}/models--{model_name.replace('/', '--')}"; then
    echo "[minio-prefetch] shared model cache dir sync completed"
  else
    echo "[minio-prefetch] shared model cache dir not found, trying full shared cache"
    if mc mirror --overwrite "cache/{MINIO_MODEL_CACHE_BUCKET}/{minio_global_cache_prefix}" "{cache_mount_path}"; then
      echo "[minio-prefetch] full shared cache sync completed"
    else
      echo "[minio-prefetch] shared cache sync failed or not found"
      if [ "$MINIO_STRICT_PREFETCH" = "1" ]; then
        echo "[minio-prefetch] strict mode enabled; failing startup"
        exit 1
      fi
      echo "[minio-prefetch] continuing, vLLM may download from Hugging Face"
    fi
  fi
fi
""".strip()
            pod_spec["initContainers"] = [
                {
                    "name": "minio-model-cache-prefetch",
                    "image": MINIO_MODEL_CACHE_PREFETCH_IMAGE,
                    "imagePullPolicy": "IfNotPresent",
                    "command": ["/bin/sh", "-c", prefetch_script],
                    "env": [
                        {
                            "name": "MINIO_ACCESS_KEY",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_NAME,
                                    "key": MINIO_MODEL_CACHE_ACCESS_KEY_SECRET_KEY,
                                }
                            },
                        },
                        {
                            "name": "MINIO_SECRET_KEY",
                            "valueFrom": {
                                "secretKeyRef": {
                                    "name": MINIO_MODEL_CACHE_SECRET_KEY_SECRET_NAME,
                                    "key": MINIO_MODEL_CACHE_SECRET_KEY_SECRET_KEY,
                                }
                            },
                        },
                        {"name": "MINIO_STRICT_PREFETCH", "value": strict_mode},
                    ],
                    "volumeMounts": [
                        {
                            "name": MODEL_CACHE_VOLUME_NAME,
                            "mountPath": cache_mount_path,
                        }
                    ],
                }
            ]

    return {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": {
            "name": deployment_name,
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
            "ownerReferences": [owner_ref],
        },
        "spec": {
            "replicas": int(spec["replicas"]),
            # GPU workloads often cannot run surge pods on the same node.
            # Recreate avoids rolling-update surge storms with admission failures.
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": selector_labels},
            "template": {
                "metadata": {
                    "labels": {
                        **labels,
                        **selector_labels,
                    },
                    "annotations": annotations,
                },
                "spec": pod_spec,
            },
        },
    }


def _service_manifest(
    *,
    name: str,
    namespace: str,
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    owner_ref: Dict[str, Any],
) -> Dict[str, Any]:
    labels = _labels(name, spec, meta)
    annotations = _build_annotations(namespace, spec)
    _, service_name = _resource_names(name)

    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {
            "name": service_name,
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
            "ownerReferences": [owner_ref],
        },
        "spec": {
            "type": "ClusterIP",
            "selector": {
                "llm.platform/name": name,
                "llm.platform/component": "inference",
            },
            "ports": [
                {
                    "name": "http",
                    "protocol": "TCP",
                    "port": VLLM_PORT,
                    "targetPort": VLLM_PORT,
                }
            ],
        },
    }


def _httproute_manifest(
    *,
    name: str,
    namespace: str,
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    owner_ref: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    expose = _normalized_expose(spec=spec, llm_name=name, namespace=namespace)
    if not expose["enabled"]:
        return None

    labels = _labels(name, spec, meta)
    annotations = _build_annotations(namespace, spec)
    annotations["llm.platform/exposed-hostname"] = expose["hostname"]
    annotations["llm.platform/exposed-gateway"] = (
        f"{expose['gatewayNamespace']}/{expose['gatewayName']}"
    )

    _, service_name = _resource_names(name)

    return {
        "apiVersion": f"{GATEWAY_API_GROUP}/{GATEWAY_API_VERSION}",
        "kind": "HTTPRoute",
        "metadata": {
            "name": _httproute_name(name),
            "namespace": namespace,
            "labels": labels,
            "annotations": annotations,
            "ownerReferences": [owner_ref],
        },
        "spec": {
            "parentRefs": [
                {
                    "name": expose["gatewayName"],
                    "namespace": expose["gatewayNamespace"],
                }
            ],
            "hostnames": [expose["hostname"]],
            "rules": [
                {
                    "matches": [
                        {
                            "path": {
                                "type": "PathPrefix",
                                "value": expose["pathPrefix"],
                            }
                        }
                    ],
                    "backendRefs": [
                        {
                            "name": service_name,
                            "namespace": namespace,
                            "port": VLLM_PORT,
                        }
                    ],
                }
            ],
        },
    }


def _upsert_deployment(namespace: str, manifest: Dict[str, Any], logger: logging.Logger) -> None:
    assert apps_api is not None
    name = manifest["metadata"]["name"]
    try:
        apps_api.read_namespaced_deployment(name=name, namespace=namespace)
        # Strategic merge patch does not remove omitted fields in pod template.
        # Force cleanup when placement constraints were removed from CR spec.
        pod_spec = manifest.setdefault("spec", {}).setdefault("template", {}).setdefault("spec", {})
        if "nodeName" not in pod_spec:
            pod_spec["nodeName"] = None
        if "nodeSelector" not in pod_spec:
            pod_spec["nodeSelector"] = None
        apps_api.patch_namespaced_deployment(name=name, namespace=namespace, body=manifest)
        logger.info("Patched Deployment %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status != 404:
            raise
        apps_api.create_namespaced_deployment(namespace=namespace, body=manifest)
        logger.info("Created Deployment %s/%s.", namespace, name)


def _upsert_service(namespace: str, manifest: Dict[str, Any], logger: logging.Logger) -> None:
    assert core_api is not None
    name = manifest["metadata"]["name"]
    try:
        core_api.read_namespaced_service(name=name, namespace=namespace)
        core_api.patch_namespaced_service(name=name, namespace=namespace, body=manifest)
        logger.info("Patched Service %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status != 404:
            raise
        core_api.create_namespaced_service(namespace=namespace, body=manifest)
        logger.info("Created Service %s/%s.", namespace, name)


def _upsert_httproute(namespace: str, manifest: Dict[str, Any], logger: logging.Logger) -> None:
    api = client.CustomObjectsApi()
    name = str(manifest.get("metadata", {}).get("name", "")).strip()
    if not name:
        raise kopf.PermanentError("HTTPRoute manifest metadata.name is empty.")
    try:
        api.get_namespaced_custom_object(
            group=GATEWAY_API_GROUP,
            version=GATEWAY_API_VERSION,
            namespace=namespace,
            plural=GATEWAY_HTTPROUTE_PLURAL,
            name=name,
        )
        api.patch_namespaced_custom_object(
            group=GATEWAY_API_GROUP,
            version=GATEWAY_API_VERSION,
            namespace=namespace,
            plural=GATEWAY_HTTPROUTE_PLURAL,
            name=name,
            body=manifest,
        )
        logger.info("Patched HTTPRoute %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status != 404:
            raise
        api.create_namespaced_custom_object(
            group=GATEWAY_API_GROUP,
            version=GATEWAY_API_VERSION,
            namespace=namespace,
            plural=GATEWAY_HTTPROUTE_PLURAL,
            body=manifest,
        )
        logger.info("Created HTTPRoute %s/%s.", namespace, name)


def _delete_httproute(namespace: str, name: str, logger: logging.Logger) -> None:
    api = client.CustomObjectsApi()
    try:
        api.delete_namespaced_custom_object(
            group=GATEWAY_API_GROUP,
            version=GATEWAY_API_VERSION,
            namespace=namespace,
            plural=GATEWAY_HTTPROUTE_PLURAL,
            name=name,
        )
        logger.info("Deleted HTTPRoute %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status == 404:
            logger.info("HTTPRoute %s/%s already removed.", namespace, name)
            return
        raise


def _delete_deployment(namespace: str, name: str, logger: logging.Logger) -> None:
    assert apps_api is not None
    try:
        apps_api.delete_namespaced_deployment(
            name=name,
            namespace=namespace,
            body=client.V1DeleteOptions(propagation_policy="Background"),
        )
        logger.info("Deleted Deployment %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status == 404:
            logger.info("Deployment %s/%s already removed.", namespace, name)
            return
        raise


def _delete_service(namespace: str, name: str, logger: logging.Logger) -> None:
    assert core_api is not None
    try:
        core_api.delete_namespaced_service(name=name, namespace=namespace)
        logger.info("Deleted Service %s/%s.", namespace, name)
    except ApiException as exc:
        if exc.status == 404:
            logger.info("Service %s/%s already removed.", namespace, name)
            return
        raise


def _ready_replicas(namespace: str, llm_name: str, logger: logging.Logger) -> int:
    assert apps_api is not None
    deployment_name, _ = _resource_names(llm_name)
    try:
        deployment = apps_api.read_namespaced_deployment(
            name=deployment_name, namespace=namespace
        )
    except ApiException as exc:
        if exc.status == 404:
            logger.info(
                "Deployment %s/%s not found while syncing status.", namespace, deployment_name
            )
            return 0
        raise
    return int((deployment.status.ready_replicas or 0))


def _desired_deployment_replicas(namespace: str, llm_name: str, logger: logging.Logger) -> int:
    assert apps_api is not None
    deployment_name, _ = _resource_names(llm_name)
    try:
        deployment = apps_api.read_namespaced_deployment(
            name=deployment_name, namespace=namespace
        )
    except ApiException as exc:
        if exc.status == 404:
            logger.info(
                "Deployment %s/%s not found while reading desired replicas.",
                namespace,
                deployment_name,
            )
            return 0
        raise
    return int((deployment.spec.replicas or 0))


def _deployment_exists(namespace: str, llm_name: str) -> bool:
    assert apps_api is not None
    deployment_name, _ = _resource_names(llm_name)
    try:
        apps_api.read_namespaced_deployment(name=deployment_name, namespace=namespace)
        return True
    except ApiException as exc:
        if exc.status == 404:
            return False
        raise


def _deployment_probe_settings_drift(
    *,
    namespace: str,
    llm_name: str,
    logger: logging.Logger,
) -> Tuple[bool, str]:
    assert apps_api is not None
    deployment_name, _ = _resource_names(llm_name)
    try:
        deployment = apps_api.read_namespaced_deployment(
            name=deployment_name,
            namespace=namespace,
        )
    except ApiException as exc:
        if exc.status == 404:
            return False, ""
        raise

    pod_spec = deployment.spec.template.spec if deployment and deployment.spec and deployment.spec.template else None
    containers = list(pod_spec.containers or []) if pod_spec is not None else []
    if not containers:
        return False, ""
    container = next((item for item in containers if item.name == "vllm"), containers[0])

    startup_probe = container.startup_probe
    readiness_probe = container.readiness_probe
    liveness_probe = container.liveness_probe

    expected_startup_period = max(STARTUP_PROBE_PERIOD_SECONDS, 1)
    expected_startup_failure = max(STARTUP_PROBE_FAILURE_THRESHOLD, 1)
    expected_startup_timeout = max(STARTUP_PROBE_TIMEOUT_SECONDS, 1)

    drift_reasons: List[str] = []

    if startup_probe is None:
        drift_reasons.append("startupProbe missing")
    else:
        if int(startup_probe.period_seconds or 0) != expected_startup_period:
            drift_reasons.append(
                f"startupProbe.periodSeconds={startup_probe.period_seconds} expected={expected_startup_period}"
            )
        if int(startup_probe.failure_threshold or 0) != expected_startup_failure:
            drift_reasons.append(
                f"startupProbe.failureThreshold={startup_probe.failure_threshold} expected={expected_startup_failure}"
            )
        if int(startup_probe.timeout_seconds or 0) != expected_startup_timeout:
            drift_reasons.append(
                f"startupProbe.timeoutSeconds={startup_probe.timeout_seconds} expected={expected_startup_timeout}"
            )

    # Keep readiness/liveness settings stable too: old deployments may keep stale probe values.
    if readiness_probe is None:
        drift_reasons.append("readinessProbe missing")
    else:
        if int(readiness_probe.initial_delay_seconds or 0) != 20:
            drift_reasons.append(
                f"readinessProbe.initialDelaySeconds={readiness_probe.initial_delay_seconds} expected=20"
            )
        if int(readiness_probe.period_seconds or 0) != 10:
            drift_reasons.append(
                f"readinessProbe.periodSeconds={readiness_probe.period_seconds} expected=10"
            )
        if int(readiness_probe.failure_threshold or 0) != 12:
            drift_reasons.append(
                f"readinessProbe.failureThreshold={readiness_probe.failure_threshold} expected=12"
            )
        if int(readiness_probe.timeout_seconds or 0) != 2:
            drift_reasons.append(
                f"readinessProbe.timeoutSeconds={readiness_probe.timeout_seconds} expected=2"
            )

    if liveness_probe is None:
        drift_reasons.append("livenessProbe missing")
    else:
        if int(liveness_probe.initial_delay_seconds or 0) != 90:
            drift_reasons.append(
                f"livenessProbe.initialDelaySeconds={liveness_probe.initial_delay_seconds} expected=90"
            )
        if int(liveness_probe.period_seconds or 0) != 20:
            drift_reasons.append(
                f"livenessProbe.periodSeconds={liveness_probe.period_seconds} expected=20"
            )
        if int(liveness_probe.failure_threshold or 0) != 3:
            drift_reasons.append(
                f"livenessProbe.failureThreshold={liveness_probe.failure_threshold} expected=3"
            )
        if int(liveness_probe.timeout_seconds or 0) != 2:
            drift_reasons.append(
                f"livenessProbe.timeoutSeconds={liveness_probe.timeout_seconds} expected=2"
            )

    if not drift_reasons:
        return False, ""
    return True, "; ".join(drift_reasons)


def _status_values(ready_replicas: int, desired_replicas: int) -> Tuple[str, str]:
    if desired_replicas > 0 and ready_replicas >= desired_replicas:
        return "Running", f"Serving traffic: {ready_replicas}/{desired_replicas} replicas are ready."
    return "Pending", f"Waiting for readiness: {ready_replicas}/{desired_replicas} replicas are ready."


def _is_path_changed(
    diff: Iterable[Tuple[str, Tuple[str, ...], Any, Any]], path_prefix: Tuple[str, ...]
) -> bool:
    for _, changed_path, _, _ in diff:
        if tuple(changed_path[: len(path_prefix)]) == path_prefix:
            return True
    return False


def _reconcile_resources(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    namespace: str,
    name: str,
    logger: logging.Logger,
) -> None:
    owner_ref = _owner_reference(body)
    deployment_manifest = _deployment_manifest(
        name=name,
        namespace=namespace,
        spec=spec,
        meta=meta,
        owner_ref=owner_ref,
    )
    service_manifest = _service_manifest(
        name=name,
        namespace=namespace,
        spec=spec,
        meta=meta,
        owner_ref=owner_ref,
    )
    httproute_manifest = _httproute_manifest(
        name=name,
        namespace=namespace,
        spec=spec,
        meta=meta,
        owner_ref=owner_ref,
    )

    _upsert_deployment(namespace=namespace, manifest=deployment_manifest, logger=logger)
    _upsert_service(namespace=namespace, manifest=service_manifest, logger=logger)
    if httproute_manifest is not None:
        _upsert_httproute(namespace=namespace, manifest=httproute_manifest, logger=logger)
    else:
        _delete_httproute(namespace=namespace, name=_httproute_name(name), logger=logger)


def _reconcile_with_gpu_guard(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
) -> bool:
    compatibility_error = _compatibility_validation_error(spec, logger)
    if compatibility_error:
        if _defer_transient_guard_during_cluster_stabilization(
            patch=patch,
            logger=logger,
            namespace=namespace,
            name=name,
            guard_message=compatibility_error,
        ):
            return False
        logger.warning(
            "Compatibility guard failed for %s/%s: %s Deployment reconciliation skipped.",
            namespace,
            name,
            compatibility_error,
        )
        _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
        _set_failed_status(patch, compatibility_error)
        return False

    if _trip_max_model_len_config_guard(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return False

    if _trip_max_model_len_runtime_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return False

    if _trip_illegal_instruction_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return False

    if _trip_runtime_restart_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return False

    if _trip_admission_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return False

    desired_replicas = int(spec.get("replicas", 1))
    if _is_gpu_mode(spec):
        available_replicas, details = _available_gpu_replicas(
            spec=spec, namespace=namespace, llm_name=name, logger=logger
        )
        if desired_replicas > available_replicas:
            capacity_message = (
                f"Insufficient GPU capacity: requested={desired_replicas}, "
                f"available={available_replicas}. {details}"
            )
            if _defer_transient_guard_during_cluster_stabilization(
                patch=patch,
                logger=logger,
                namespace=namespace,
                name=name,
                guard_message=capacity_message,
            ):
                return False
            logger.warning(
                "Insufficient GPU capacity for %s/%s: requested=%s, available=%s (%s). "
                "Deployment reconciliation skipped.",
                namespace,
                name,
                desired_replicas,
                available_replicas,
                details,
            )
            _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
            patch.status["phase"] = "Failed"
            patch.status["readyReplicas"] = 0
            patch.status["message"] = capacity_message
            return False
    else:
        available_replicas, details = _available_cpu_replicas(
            spec=spec, namespace=namespace, llm_name=name, logger=logger
        )
        if desired_replicas > available_replicas:
            capacity_message = (
                f"Insufficient CPU capacity: requested={desired_replicas}, "
                f"available={available_replicas}. {details}"
            )
            if _defer_transient_guard_during_cluster_stabilization(
                patch=patch,
                logger=logger,
                namespace=namespace,
                name=name,
                guard_message=capacity_message,
            ):
                return False
            logger.warning(
                "Insufficient CPU capacity for %s/%s: requested=%s, available=%s (%s). "
                "Deployment reconciliation skipped.",
                namespace,
                name,
                desired_replicas,
                available_replicas,
                details,
            )
            _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
            patch.status["phase"] = "Failed"
            patch.status["readyReplicas"] = 0
            patch.status["message"] = capacity_message
            return False

    _reconcile_resources(
        body=body,
        spec=spec,
        meta=meta,
        namespace=namespace,
        name=name,
        logger=logger,
    )
    return True


def _sync_status(
    *,
    spec: Dict[str, Any],
    status: Dict[str, Any],
    patch: kopf.Patch,
    namespace: str,
    name: str,
    logger: logging.Logger,
) -> None:
    compatibility_error = _compatibility_validation_error(spec, logger)
    if compatibility_error:
        if _defer_transient_guard_during_cluster_stabilization(
            patch=patch,
            logger=logger,
            namespace=namespace,
            name=name,
            guard_message=compatibility_error,
        ):
            return
        _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
        if (
            status.get("phase") != "Failed"
            or status.get("readyReplicas") != 0
            or status.get("message") != compatibility_error
        ):
            patch.status["phase"] = "Failed"
            patch.status["readyReplicas"] = 0
            patch.status["message"] = compatibility_error
            logger.info(
                "Status pinned to Failed for %s/%s by compatibility guard: %s",
                namespace,
                name,
                compatibility_error,
            )
        return

    desired_replicas = int(spec.get("replicas", 1))
    if _trip_max_model_len_config_guard(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return

    if _trip_max_model_len_runtime_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return

    if _trip_illegal_instruction_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return

    if _trip_runtime_restart_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return

    if _trip_admission_circuit_breaker(
        spec=spec,
        namespace=namespace,
        name=name,
        patch=patch,
        logger=logger,
    ):
        return

    deployment_replicas = _desired_deployment_replicas(
        namespace=namespace, llm_name=name, logger=logger
    )
    status_message = str(status.get("message", ""))
    if (
        desired_replicas > 0
        and deployment_replicas == 0
        and "Circuit breaker:" in status_message
    ):
        if (
            status.get("phase") != "Failed"
            or status.get("readyReplicas") != 0
            or status.get("message") != status_message
        ):
            patch.status["phase"] = "Failed"
            patch.status["readyReplicas"] = 0
            patch.status["message"] = status_message
            logger.info(
                "Status pinned to Failed for %s/%s because circuit breaker paused deployment.",
                namespace,
                name,
            )
        return

    ready = _ready_replicas(namespace=namespace, llm_name=name, logger=logger)
    if _is_gpu_mode(spec):
        available_replicas, details = _available_gpu_replicas(
            spec=spec, namespace=namespace, llm_name=name, logger=logger
        )
        if desired_replicas > available_replicas:
            message = (
                f"Insufficient GPU capacity: requested={desired_replicas}, "
                f"available={available_replicas}. {details}"
            )
            if _defer_transient_guard_during_cluster_stabilization(
                patch=patch,
                logger=logger,
                namespace=namespace,
                name=name,
                guard_message=message,
            ):
                return
            phase = "Failed"
            _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
        else:
            phase, message = _status_values(ready_replicas=ready, desired_replicas=desired_replicas)
    else:
        available_replicas, details = _available_cpu_replicas(
            spec=spec, namespace=namespace, llm_name=name, logger=logger
        )
        if desired_replicas > available_replicas:
            message = (
                f"Insufficient CPU capacity: requested={desired_replicas}, "
                f"available={available_replicas}. {details}"
            )
            if _defer_transient_guard_during_cluster_stabilization(
                patch=patch,
                logger=logger,
                namespace=namespace,
                name=name,
                guard_message=message,
            ):
                return
            phase = "Failed"
            _scale_deployment(namespace=namespace, llm_name=name, replicas=0, logger=logger)
        else:
            phase, message = _status_values(ready_replicas=ready, desired_replicas=desired_replicas)

    if (
        status.get("phase") != phase
        or status.get("readyReplicas") != ready
        or status.get("message") != message
    ):
        patch.status["phase"] = phase
        patch.status["readyReplicas"] = ready
        patch.status["message"] = message
        logger.info(
            "Status updated for %s/%s: phase=%s, readyReplicas=%s, message=%s",
            namespace,
            name,
            phase,
            ready,
            message,
        )


@kopf.on.create(API_GROUP, API_VERSION, PLURAL)
def on_create(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    namespace: str,
    name: str,
    status: Dict[str, Any],
    patch: kopf.Patch,
    logger: logging.Logger,
    **_: Any,
) -> None:
    with _reconcile_metrics("create", logger):
        logger.info("Create event for LLMDeployment %s/%s.", namespace, name)
        patch.status["phase"] = "Pending"
        patch.status["readyReplicas"] = 0
        patch.status["message"] = "Reconciling resources."

        reconciled = _reconcile_with_gpu_guard(
            body=body,
            spec=spec,
            meta=meta,
            namespace=namespace,
            name=name,
            patch=patch,
            logger=logger,
        )
        if not reconciled:
            return
        _sync_status(
            spec=spec,
            status=status,
            patch=patch,
            namespace=namespace,
            name=name,
            logger=logger,
        )


@kopf.on.update(API_GROUP, API_VERSION, PLURAL)
def on_update(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    namespace: str,
    name: str,
    status: Dict[str, Any],
    diff: Iterable[Tuple[str, Tuple[str, ...], Any, Any]],
    patch: kopf.Patch,
    logger: logging.Logger,
    **_: Any,
) -> None:
    with _reconcile_metrics("update", logger):
        diff_list = list(diff)
        spec_changed = _is_path_changed(diff_list, ("spec",))
        metadata_labels_changed = _is_path_changed(diff_list, ("metadata", "labels"))
        status_changed = _is_path_changed(diff_list, ("status",))

        if not spec_changed and not metadata_labels_changed:
            logger.info(
                (
                    "Update event for LLMDeployment %s/%s without spec/label changes "
                    "(status_changed=%s). Skipping reconcile."
                ),
                namespace,
                name,
                status_changed,
            )
            return

        replicas_changed = _is_path_changed(diff_list, ("spec", "replicas"))
        model_version_changed = _is_path_changed(diff_list, ("spec", "modelVersion"))
        model_name_changed = _is_path_changed(diff_list, ("spec", "modelName"))
        inference_changed = _is_path_changed(diff_list, ("spec", "inference"))

        logger.info(
            (
                "Update event for LLMDeployment %s/%s. "
                "replicas_changed=%s, model_version_changed=%s, model_name_changed=%s, "
                "inference_changed=%s, metadata_labels_changed=%s"
            ),
            namespace,
            name,
            replicas_changed,
            model_version_changed,
            model_name_changed,
            inference_changed,
            metadata_labels_changed,
        )

        if replicas_changed:
            logger.info("Applying scale update for %s/%s.", namespace, name)
        if model_version_changed or model_name_changed or inference_changed:
            logger.info("Applying model/inference rollout update for %s/%s.", namespace, name)

        reconciled = _reconcile_with_gpu_guard(
            body=body,
            spec=spec,
            meta=meta,
            namespace=namespace,
            name=name,
            patch=patch,
            logger=logger,
        )
        if not reconciled:
            return
        _sync_status(
            spec=spec,
            status=status,
            patch=patch,
            namespace=namespace,
            name=name,
            logger=logger,
        )


@kopf.on.resume(API_GROUP, API_VERSION, PLURAL)
def on_resume(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    namespace: str,
    name: str,
    status: Dict[str, Any],
    patch: kopf.Patch,
    logger: logging.Logger,
    **_: Any,
) -> None:
    with _reconcile_metrics("resume", logger):
        logger.info(
            "Resume event for LLMDeployment %s/%s. Reconciling desired state.",
            namespace,
            name,
        )
        reconciled = _reconcile_with_gpu_guard(
            body=body,
            spec=spec,
            meta=meta,
            namespace=namespace,
            name=name,
            patch=patch,
            logger=logger,
        )
        if not reconciled:
            return
        _sync_status(
            spec=spec,
            status=status,
            patch=patch,
            namespace=namespace,
            name=name,
            logger=logger,
        )


@kopf.timer(
    API_GROUP,
    API_VERSION,
    PLURAL,
    interval=STATUS_SYNC_INTERVAL_SECONDS,
    sharp=True,
    initial_delay=5.0,
)
def status_timer(
    *,
    body: Dict[str, Any],
    spec: Dict[str, Any],
    meta: Dict[str, Any],
    status: Dict[str, Any],
    namespace: str,
    name: str,
    patch: kopf.Patch,
    logger: logging.Logger,
    **_: Any,
) -> None:
    _cleanup_terminal_and_unknown_pods(namespace=namespace, llm_name=name, logger=logger)
    _cleanup_stale_diagnostic_pods(namespace=namespace, logger=logger)

    desired_replicas = int(spec.get("replicas", 1))
    if desired_replicas > 0:
        deployment_exists = _deployment_exists(namespace=namespace, llm_name=name)
        if deployment_exists and _maybe_auto_recover_paused_deployment(
            spec=spec,
            status=status,
            patch=patch,
            namespace=namespace,
            name=name,
            logger=logger,
        ):
            logger.info(
                "Running self-heal reconcile for %s/%s after auto-recovery trigger.",
                namespace,
                name,
            )
            _reconcile_with_gpu_guard(
                body=body,
                spec=spec,
                meta=meta,
                namespace=namespace,
                name=name,
                patch=patch,
                logger=logger,
            )
        elif not deployment_exists:
            logger.info(
                "Deployment for %s/%s is missing. Running self-heal reconcile from timer.",
                namespace,
                name,
            )
            _reconcile_with_gpu_guard(
                body=body,
                spec=spec,
                meta=meta,
                namespace=namespace,
                name=name,
                patch=patch,
                logger=logger,
            )
        else:
            deployment_replicas = _desired_deployment_replicas(
                namespace=namespace,
                llm_name=name,
                logger=logger,
            )
            status_phase = str(status.get("phase", "")).strip()
            status_message = str(status.get("message", "")).strip()
            paused_by_guard = (
                deployment_replicas == 0
                and status_phase == "Failed"
                and bool(status_message)
            )
            if deployment_replicas != desired_replicas and not paused_by_guard:
                logger.info(
                    (
                        "Replica drift detected for %s/%s: deployment replicas=%s, "
                        "spec replicas=%s. Running self-heal reconcile from timer."
                    ),
                    namespace,
                    name,
                    deployment_replicas,
                    desired_replicas,
                )
                _reconcile_with_gpu_guard(
                    body=body,
                    spec=spec,
                    meta=meta,
                    namespace=namespace,
                    name=name,
                    patch=patch,
                    logger=logger,
                )

            has_probe_drift, drift_details = _deployment_probe_settings_drift(
                namespace=namespace,
                llm_name=name,
                logger=logger,
            )
            if has_probe_drift:
                logger.info(
                    (
                        "Probe config drift detected for %s/%s (%s). "
                        "Running self-heal reconcile from timer."
                    ),
                    namespace,
                    name,
                    drift_details,
                )
                _reconcile_with_gpu_guard(
                    body=body,
                    spec=spec,
                    meta=meta,
                    namespace=namespace,
                    name=name,
                    patch=patch,
                    logger=logger,
                )

    _sync_status(
        spec=spec,
        status=status,
        patch=patch,
        namespace=namespace,
        name=name,
        logger=logger,
    )
    _update_deployment_status_metrics(logger)


@kopf.on.delete(API_GROUP, API_VERSION, PLURAL)
def on_delete(
    *,
    namespace: str,
    name: str,
    logger: logging.Logger,
    **_: Any,
) -> None:
    with _reconcile_metrics("delete", logger):
        logger.info("Delete event for LLMDeployment %s/%s.", namespace, name)
        _clear_auto_recovery_state(namespace, name)
        deployment_name, service_name = _resource_names(name)
        route_name = _httproute_name(name)
        _delete_deployment(namespace=namespace, name=deployment_name, logger=logger)
        _delete_service(namespace=namespace, name=service_name, logger=logger)
        _delete_httproute(namespace=namespace, name=route_name, logger=logger)
        logger.info("Cleanup completed for %s/%s.", namespace, name)
