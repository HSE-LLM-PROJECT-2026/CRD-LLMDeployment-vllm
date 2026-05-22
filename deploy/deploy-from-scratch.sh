#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

KUBECONFIG_PATH="${KUBECONFIG_PATH:-/home/oleg/Documents/hse-llm-project/cluster-config/llm_proj_talos/kubeconfig}"
NAMESPACE="${NAMESPACE:-hse-llm-project}"
CONTROLLER_IMAGE="${CONTROLLER_IMAGE:-awesomecosmonaut/llmdeployment-vllm-controller:latest}"
CRD_FILE="${CRD_FILE:-$PROJECT_DIR/crd-definition.yaml}"
TRAFFIC_ROUTE_CRD_FILE="${TRAFFIC_ROUTE_CRD_FILE:-$PROJECT_DIR/trafficroute-crd-definition.yaml}"
MANIFEST_TEMPLATE="${MANIFEST_TEMPLATE:-$SCRIPT_DIR/controller-runtime.yaml}"
RENDERED_MANIFEST="/tmp/llmdeployment-vllm-controller-runtime.yaml"
MODEL_CACHE_MANIFEST="${MODEL_CACHE_MANIFEST:-$SCRIPT_DIR/vllm-model-cache-hostpath.yaml}"
APPLY_MODEL_CACHE_MANIFEST="${APPLY_MODEL_CACHE_MANIFEST:-true}"
HF_TOKEN_SECRET_NAME="${HF_TOKEN_SECRET_NAME:-huggingface-token}"
HF_TOKEN_SECRET_KEY="${HF_TOKEN_SECRET_KEY:-token}"
HF_TOKEN="${HF_TOKEN:-}"
HF_TOKEN_FILE="${HF_TOKEN_FILE:-}"

log() {
  echo "[llmdeployment-vllm-controller] $*"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[llmdeployment-vllm-controller] ERROR: command not found: $1" >&2
    exit 1
  }
}

ensure_hf_token_secret() {
  local token_value="${HF_TOKEN}"

  if [[ -z "$token_value" && -n "$HF_TOKEN_FILE" ]]; then
    [[ -f "$HF_TOKEN_FILE" ]] || {
      echo "[llmdeployment-vllm-controller] ERROR: HF_TOKEN_FILE not found: $HF_TOKEN_FILE" >&2
      exit 1
    }
    token_value="$(tr -d '\r\n' < "$HF_TOKEN_FILE")"
  fi

  if [[ -z "$token_value" ]]; then
    if kubectl get secret "$HF_TOKEN_SECRET_NAME" -n "$NAMESPACE" >/dev/null 2>&1; then
      log "Using existing HF token secret: $NAMESPACE/$HF_TOKEN_SECRET_NAME"
    else
      log "HF token not provided and secret $NAMESPACE/$HF_TOKEN_SECRET_NAME not found. Gated models may fail."
    fi
    return 0
  fi

  local tmp_token_file
  tmp_token_file="$(mktemp)"
  trap 'rm -f "$tmp_token_file"' RETURN
  printf '%s' "$token_value" > "$tmp_token_file"

  kubectl -n "$NAMESPACE" create secret generic "$HF_TOKEN_SECRET_NAME" \
    --from-file="${HF_TOKEN_SECRET_KEY}=$tmp_token_file" \
    --dry-run=client -o yaml | kubectl apply -f - >/dev/null

  trap - RETURN
  rm -f "$tmp_token_file"
  log "HF token secret ensured: $NAMESPACE/$HF_TOKEN_SECRET_NAME (key: $HF_TOKEN_SECRET_KEY)"
}

need_cmd kubectl

[[ -f "$KUBECONFIG_PATH" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: kubeconfig not found: $KUBECONFIG_PATH" >&2
  exit 1
}

[[ -f "$CRD_FILE" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: CRD file not found: $CRD_FILE" >&2
  exit 1
}

[[ -f "$TRAFFIC_ROUTE_CRD_FILE" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: TrafficRoute CRD file not found: $TRAFFIC_ROUTE_CRD_FILE" >&2
  exit 1
}

[[ -f "$MANIFEST_TEMPLATE" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: manifest template not found: $MANIFEST_TEMPLATE" >&2
  exit 1
}

export KUBECONFIG="$KUBECONFIG_PATH"

log "Namespace: $NAMESPACE"
log "Controller image: $CONTROLLER_IMAGE"
log "Kubeconfig: $KUBECONFIG_PATH"
log "HF token secret: ${HF_TOKEN_SECRET_NAME:-<disabled>}/${HF_TOKEN_SECRET_KEY}"

kubectl create ns "$NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
ensure_hf_token_secret

if [[ "${APPLY_MODEL_CACHE_MANIFEST,,}" == "true" || "${APPLY_MODEL_CACHE_MANIFEST,,}" == "1" || "${APPLY_MODEL_CACHE_MANIFEST,,}" == "yes" || "${APPLY_MODEL_CACHE_MANIFEST,,}" == "on" ]]; then
  if [[ -f "$MODEL_CACHE_MANIFEST" ]]; then
    log "Applying model cache manifest: $MODEL_CACHE_MANIFEST"
    kubectl apply -f "$MODEL_CACHE_MANIFEST"
  else
    log "Model cache manifest not found, skipping: $MODEL_CACHE_MANIFEST"
  fi
fi

kubectl apply -f "$CRD_FILE"
kubectl apply -f "$TRAFFIC_ROUTE_CRD_FILE"

sed \
  -e "s|__NAMESPACE__|$NAMESPACE|g" \
  -e "s|__CONTROLLER_IMAGE__|$CONTROLLER_IMAGE|g" \
  -e "s|__HF_TOKEN_SECRET_NAME__|$HF_TOKEN_SECRET_NAME|g" \
  -e "s|__HF_TOKEN_SECRET_KEY__|$HF_TOKEN_SECRET_KEY|g" \
  "$MANIFEST_TEMPLATE" > "$RENDERED_MANIFEST"

kubectl apply -f "$RENDERED_MANIFEST"
if ! kubectl rollout status deployment/llmdeployment-vllm-controller -n "$NAMESPACE" --timeout=180s; then
  log "Rollout failed. Printing diagnostics:"
  kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/name=llmdeployment-vllm-controller -o wide || true
  kubectl describe pods -n "$NAMESPACE" -l app.kubernetes.io/name=llmdeployment-vllm-controller || true
  exit 1
fi
kubectl get pods -n "$NAMESPACE" -l app.kubernetes.io/name=llmdeployment-vllm-controller -o wide

log "Deploy completed."
