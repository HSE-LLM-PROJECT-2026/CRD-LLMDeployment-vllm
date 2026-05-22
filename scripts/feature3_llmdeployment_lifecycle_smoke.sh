#!/bin/bash
set -euo pipefail

NAMESPACE="${NAMESPACE:-hse-llm-project}"
TIMEOUT_SECONDS="${TIMEOUT_SECONDS:-240}"
POLL_SECONDS="${POLL_SECONDS:-3}"
K8S_REQUEST_TIMEOUT="${K8S_REQUEST_TIMEOUT:-8s}"
MODEL_NAME="${MODEL_NAME:-HuggingFaceTB/SmolLM2-135M-Instruct}"
MODEL_VERSION="${MODEL_VERSION:-main}"
CLUSTER_ID="${CLUSTER_ID:-single-cluster-smoke}"
INITIAL_REPLICAS="${INITIAL_REPLICAS:-1}"
UPDATED_REPLICAS="${UPDATED_REPLICAS:-2}"
INITIAL_MAX_TOKENS="${INITIAL_MAX_TOKENS:-256}"
UPDATED_MAX_TOKENS="${UPDATED_MAX_TOKENS:-384}"

if ! command -v kubectl >/dev/null 2>&1; then
  echo "[feature3-smoke] kubectl is required" >&2
  exit 1
fi

if [[ "$INITIAL_REPLICAS" -lt 1 || "$UPDATED_REPLICAS" -lt 1 ]]; then
  echo "[feature3-smoke] replicas must be >= 1" >&2
  exit 1
fi

if [[ "$INITIAL_MAX_TOKENS" -lt 1 || "$UPDATED_MAX_TOKENS" -lt 1 ]]; then
  echo "[feature3-smoke] max tokens must be >= 1" >&2
  exit 1
fi

SMOKE_NAME="feature3-smoke-$(date +%s)-$RANDOM"
DEPLOY_NAME="${SMOKE_NAME}-deploy"
SERVICE_NAME="${SMOKE_NAME}-svc"
START_TS="$(date +%s)"
TMP_MANIFEST="$(mktemp)"
CLEANUP_DONE=0

kctl() {
  kubectl --request-timeout="$K8S_REQUEST_TIMEOUT" "$@"
}

cleanup() {
  if [[ "$CLEANUP_DONE" -eq 1 ]]; then
    rm -f "$TMP_MANIFEST" >/dev/null 2>&1 || true
    return
  fi
  echo "[feature3-smoke] cleanup: deleting ${SMOKE_NAME}"
  kctl -n "$NAMESPACE" delete llmdeployment "$SMOKE_NAME" --ignore-not-found=true >/dev/null 2>&1 || true
  rm -f "$TMP_MANIFEST" >/dev/null 2>&1 || true
  CLEANUP_DONE=1
}
trap cleanup EXIT

wait_for_jsonpath_value() {
  local kind="$1"
  local name="$2"
  local jsonpath="$3"
  local expected="$4"

  while true; do
    local now
    now="$(date +%s)"
    if (( now - START_TS > TIMEOUT_SECONDS )); then
      echo "[feature3-smoke] timeout waiting ${kind}/${name} ${jsonpath}=${expected}" >&2
      return 1
    fi

    local current
    current="$(kctl -n "$NAMESPACE" get "$kind" "$name" -o "jsonpath=${jsonpath}" 2>/dev/null || true)"
    if [[ "$current" == "$expected" ]]; then
      return 0
    fi
    sleep "$POLL_SECONDS"
  done
}

wait_for_exists() {
  local kind="$1"
  local name="$2"
  while true; do
    local now
    now="$(date +%s)"
    if (( now - START_TS > TIMEOUT_SECONDS )); then
      echo "[feature3-smoke] timeout waiting ${kind}/${name} to exist" >&2
      return 1
    fi
    if kctl -n "$NAMESPACE" get "$kind" "$name" >/dev/null 2>&1; then
      return 0
    fi
    sleep "$POLL_SECONDS"
  done
}

wait_for_absent() {
  local kind="$1"
  local name="$2"
  while true; do
    local now
    now="$(date +%s)"
    if (( now - START_TS > TIMEOUT_SECONDS )); then
      echo "[feature3-smoke] timeout waiting ${kind}/${name} to be deleted" >&2
      return 1
    fi
    if ! kctl -n "$NAMESPACE" get "$kind" "$name" >/dev/null 2>&1; then
      return 0
    fi
    sleep "$POLL_SECONDS"
  done
}

cat > "$TMP_MANIFEST" <<YAML
apiVersion: llm.platform/v1alpha1
kind: LLMDeployment
metadata:
  name: ${SMOKE_NAME}
  namespace: ${NAMESPACE}
  labels:
    team: ai-platform
    product: feature3-smoke
spec:
  modelName: ${MODEL_NAME}
  modelVersion: "${MODEL_VERSION}"
  clusterId: ${CLUSTER_ID}
  replicas: ${INITIAL_REPLICAS}
  inference:
    accelerator: cpu
    maxTokens: ${INITIAL_MAX_TOKENS}
    dtype: float32
    cpuRequest: 250m
    cpuLimit: 500m
YAML

echo "[feature3-smoke] applying CR ${SMOKE_NAME}"
kctl apply --validate=false -f "$TMP_MANIFEST" >/dev/null

# 1) Create: CR -> Deployment + Service
wait_for_exists llmdeployment "$SMOKE_NAME"
wait_for_exists deployment "$DEPLOY_NAME"
wait_for_exists service "$SERVICE_NAME"

# Owner linkage checks
OWNER_DEPLOY="$(kctl -n "$NAMESPACE" get deployment "$DEPLOY_NAME" -o jsonpath='{.metadata.ownerReferences[0].kind}' 2>/dev/null || true)"
OWNER_SERVICE="$(kctl -n "$NAMESPACE" get service "$SERVICE_NAME" -o jsonpath='{.metadata.ownerReferences[0].kind}' 2>/dev/null || true)"
if [[ "$OWNER_DEPLOY" != "LLMDeployment" || "$OWNER_SERVICE" != "LLMDeployment" ]]; then
  echo "[feature3-smoke] ownerReference mismatch: deployment=${OWNER_DEPLOY}, service=${OWNER_SERVICE}" >&2
  exit 1
fi

wait_for_jsonpath_value deployment "$DEPLOY_NAME" '{.spec.replicas}' "$INITIAL_REPLICAS"

ARGS_INITIAL="$(kctl -n "$NAMESPACE" get deployment "$DEPLOY_NAME" -o jsonpath='{.spec.template.spec.containers[0].args}' 2>/dev/null || true)"
if [[ "$ARGS_INITIAL" != *"$INITIAL_MAX_TOKENS"* ]]; then
  echo "[feature3-smoke] initial deployment args do not contain maxTokens=${INITIAL_MAX_TOKENS}" >&2
  echo "[feature3-smoke] args=${ARGS_INITIAL}" >&2
  exit 1
fi

# 2) Update: CR spec syncs to Deployment
kctl -n "$NAMESPACE" patch llmdeployment "$SMOKE_NAME" --type merge -p \
  "{\"spec\":{\"replicas\":${UPDATED_REPLICAS},\"inference\":{\"maxTokens\":${UPDATED_MAX_TOKENS}}}}" >/dev/null

wait_for_jsonpath_value deployment "$DEPLOY_NAME" '{.spec.replicas}' "$UPDATED_REPLICAS"

while true; do
  now="$(date +%s)"
  if (( now - START_TS > TIMEOUT_SECONDS )); then
    echo "[feature3-smoke] timeout waiting deployment args to include maxTokens=${UPDATED_MAX_TOKENS}" >&2
    exit 1
  fi
  ARGS_UPDATED="$(kctl -n "$NAMESPACE" get deployment "$DEPLOY_NAME" -o jsonpath='{.spec.template.spec.containers[0].args}' 2>/dev/null || true)"
  if [[ "$ARGS_UPDATED" == *"$UPDATED_MAX_TOKENS"* ]]; then
    break
  fi
  sleep "$POLL_SECONDS"
done

# 3) Delete: CR deletion removes children
kctl -n "$NAMESPACE" delete llmdeployment "$SMOKE_NAME" >/dev/null

wait_for_absent llmdeployment "$SMOKE_NAME"
wait_for_absent deployment "$DEPLOY_NAME"
wait_for_absent service "$SERVICE_NAME"

CLEANUP_DONE=1
rm -f "$TMP_MANIFEST"

echo "[feature3-smoke] PASS"
echo "[feature3-smoke] verified: create -> sync children, update -> sync deployment spec, delete -> child cleanup"
