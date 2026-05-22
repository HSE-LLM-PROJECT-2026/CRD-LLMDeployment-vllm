#!/bin/bash
set -euo pipefail

KUBECONFIG_PATH="${KUBECONFIG_PATH:-/home/oleg/Documents/hse-llm-project/cluster-config/llm_proj_talos/kubeconfig}"
NAMESPACE="${NAMESPACE:-hse-llm-project}"

log() {
  echo "[llmdeployment-vllm-controller] $*"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[llmdeployment-vllm-controller] ERROR: command not found: $1" >&2
    exit 1
  }
}

need_cmd kubectl

[[ -f "$KUBECONFIG_PATH" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: kubeconfig not found: $KUBECONFIG_PATH" >&2
  exit 1
}

export KUBECONFIG="$KUBECONFIG_PATH"

log "Deleting controller resources from namespace: $NAMESPACE"
kubectl delete deployment llmdeployment-vllm-controller -n "$NAMESPACE" --ignore-not-found=true
kubectl delete rolebinding llmdeployment-vllm-controller -n "$NAMESPACE" --ignore-not-found=true
kubectl delete role llmdeployment-vllm-controller -n "$NAMESPACE" --ignore-not-found=true
kubectl delete serviceaccount llmdeployment-vllm-controller -n "$NAMESPACE" --ignore-not-found=true
kubectl delete clusterrolebinding llmdeployment-vllm-controller-cluster --ignore-not-found=true
kubectl delete clusterrole llmdeployment-vllm-controller-cluster --ignore-not-found=true

log "Delete completed."
