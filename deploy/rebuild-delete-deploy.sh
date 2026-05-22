#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SERVICE_NAME="$(basename "$(cd "$SCRIPT_DIR/.." && pwd)")"
SKIP_BUILD="${SKIP_BUILD:-false}"
KUBECONFIG_PATH="${KUBECONFIG_PATH:-/home/oleg/Documents/hse-llm-project/cluster-config/llm_proj_talos/kubeconfig}"
NAMESPACE="${NAMESPACE:-hse-llm-project}"
MODEL_CACHE_MANIFEST="${MODEL_CACHE_MANIFEST:-$SCRIPT_DIR/vllm-model-cache-hostpath.yaml}"
APPLY_MODEL_CACHE_MANIFEST="${APPLY_MODEL_CACHE_MANIFEST:-true}"
STEP_TIMEOUT_SECONDS="${STEP_TIMEOUT_SECONDS:-7200}"
BUILD_TIMEOUT_SECONDS="${BUILD_TIMEOUT_SECONDS:-7200}"
DELETE_TIMEOUT_SECONDS="${DELETE_TIMEOUT_SECONDS:-1800}"
DEPLOY_TIMEOUT_SECONDS="${DEPLOY_TIMEOUT_SECONDS:-3600}"
NETWORK_TIMEOUT_SECONDS="${NETWORK_TIMEOUT_SECONDS:-1800}"
MODEL_CACHE_TIMEOUT_SECONDS="${MODEL_CACHE_TIMEOUT_SECONDS:-600}"
STEP_RETRY_ATTEMPTS="${STEP_RETRY_ATTEMPTS:-4}"
STEP_RETRY_DELAY_SECONDS="${STEP_RETRY_DELAY_SECONDS:-5}"

log() {
  echo "[${SERVICE_NAME}] $*"
}

require_script() {
  local script_path="$1"
  [[ -x "$script_path" ]] || {
    echo "[${SERVICE_NAME}] ERROR: script not found or not executable: $script_path" >&2
    exit 1
  }
}

is_retryable_output() {
  local lowered
  lowered="$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')"
  [[ "$lowered" == *"tls handshake timeout"* ]] \
    || [[ "$lowered" == *"unable to connect to the server"* ]] \
    || [[ "$lowered" == *"i/o timeout"* ]] \
    || [[ "$lowered" == *"context deadline exceeded"* ]] \
    || [[ "$lowered" == *"http2: client connection lost"* ]] \
    || [[ "$lowered" == *"client.timeout exceeded"* ]] \
    || [[ "$lowered" == *"connection reset by peer"* ]] \
    || [[ "$lowered" == *"eof"* ]]
}

run_once() {
  local timeout_seconds="$1"
  local output_file="$2"
  shift 2
  if command -v timeout >/dev/null 2>&1; then
    timeout --foreground "${timeout_seconds}s" "$@" >"$output_file" 2>&1
  else
    "$@" >"$output_file" 2>&1
  fi
}

run_step() {
  local title="$1"
  local timeout_seconds="$2"
  shift 2

  local attempt=1
  local output_file=""
  local output=""
  local status=0

  while ((attempt <= STEP_RETRY_ATTEMPTS)); do
    log "== $title (attempt $attempt/$STEP_RETRY_ATTEMPTS, timeout: ${timeout_seconds}s) =="
    output_file="$(mktemp)"
    if run_once "$timeout_seconds" "$output_file" "$@"; then
      output="$(cat "$output_file" 2>/dev/null || true)"
      rm -f "$output_file"
      [[ -n "$output" ]] && printf '%s\n' "$output"
      return 0
    fi

    status=$?
    output="$(cat "$output_file" 2>/dev/null || true)"
    rm -f "$output_file"
    [[ -n "$output" ]] && printf '%s\n' "$output" >&2

    if ((attempt < STEP_RETRY_ATTEMPTS)) && { is_retryable_output "$output" || [[ "$status" -eq 124 ]]; }; then
      log "Retryable error in '$title'. Sleeping ${STEP_RETRY_DELAY_SECONDS}s before retry."
      sleep "$STEP_RETRY_DELAY_SECONDS"
      attempt=$((attempt + 1))
      continue
    fi
    return "$status"
  done
}

is_true() {
  case "${1,,}" in
    1|true|yes|on) return 0 ;;
    *) return 1 ;;
  esac
}

BUILD_SCRIPT="$SCRIPT_DIR/build-and-push.sh"
DELETE_SCRIPT="$SCRIPT_DIR/delete-all.sh"
DEPLOY_SCRIPT="$SCRIPT_DIR/deploy-from-scratch.sh"
NETWORK_SCRIPT="$SCRIPT_DIR/deploy-network.sh"

require_script "$DELETE_SCRIPT"
require_script "$DEPLOY_SCRIPT"

export KUBECONFIG_PATH
export NAMESPACE
export MODEL_CACHE_MANIFEST
export APPLY_MODEL_CACHE_MANIFEST

if [[ "$SKIP_BUILD" == "true" ]]; then
  log "== Skip build (SKIP_BUILD=true) =="
elif [[ -x "$BUILD_SCRIPT" ]]; then
  run_step "Build and push image" "$BUILD_TIMEOUT_SECONDS" "$BUILD_SCRIPT"
else
  log "== Build step skipped: $BUILD_SCRIPT not found =="
fi

run_step "Delete current release" "$DELETE_TIMEOUT_SECONDS" "$DELETE_SCRIPT"

if is_true "$APPLY_MODEL_CACHE_MANIFEST"; then
  if [[ -f "$MODEL_CACHE_MANIFEST" ]]; then
    if command -v kubectl >/dev/null 2>&1; then
      run_step "Apply model cache manifest ($MODEL_CACHE_MANIFEST)" \
        "$MODEL_CACHE_TIMEOUT_SECONDS" \
        env KUBECONFIG="$KUBECONFIG_PATH" kubectl apply -f "$MODEL_CACHE_MANIFEST"
    else
      log "== Model cache apply skipped: kubectl not found =="
    fi
  else
    log "== Model cache apply skipped: file not found: $MODEL_CACHE_MANIFEST =="
  fi
else
  log "== Model cache apply skipped (APPLY_MODEL_CACHE_MANIFEST=false) =="
fi

run_step "Deploy from scratch" "$DEPLOY_TIMEOUT_SECONDS" "$DEPLOY_SCRIPT"

if [[ -x "$NETWORK_SCRIPT" ]]; then
  run_step "Update HTTPRoute/network resources" "$NETWORK_TIMEOUT_SECONDS" "$NETWORK_SCRIPT"
else
  log "== Network step skipped: $NETWORK_SCRIPT not found =="
fi

log "Done: build -> delete -> deploy -> network update completed."
