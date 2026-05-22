#!/bin/bash
set -euo pipefail

NAMESPACE="${NAMESPACE:-hse-llm-project}"
SELECTOR=""
DRY_RUN="false"
REASONS="${REASONS:-UnexpectedAdmissionError,OutOfcpu,OutOfmemory,OutOfMemory}"
PAUSE_OWNER_DEPLOYMENTS="${PAUSE_OWNER_DEPLOYMENTS:-false}"

usage() {
  cat <<'EOF'
Usage:
  ./cleanup-unexpected-admission.sh [options]

Options:
  -n, --namespace <ns>    Kubernetes namespace (default: hse-llm-project)
  -l, --selector <label>  Optional label selector (example: llm.platform/name=my-deployment)
  -r, --reasons <list>    Comma-separated status.reason values to clean
                          (default: UnexpectedAdmissionError,OutOfcpu,OutOfmemory,OutOfMemory)
      --pause-owners      Scale related inference Deployments to 0 before pod cleanup
                          (recommended when pod storm is still ongoing)
      --dry-run           Only print matching pods, do not delete
  -h, --help              Show this help

What it deletes:
  Pods with:
    status.phase  = Failed
    status.reason in --reasons list
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--namespace)
      NAMESPACE="${2:-}"
      if [[ -z "$NAMESPACE" ]]; then
        echo "Error: namespace value is required." >&2
        exit 1
      fi
      shift 2
      ;;
    -l|--selector)
      SELECTOR="${2:-}"
      if [[ -z "$SELECTOR" ]]; then
        echo "Error: selector value is required." >&2
        exit 1
      fi
      shift 2
      ;;
    -r|--reasons)
      REASONS="${2:-}"
      if [[ -z "$REASONS" ]]; then
        echo "Error: reasons value is required." >&2
        exit 1
      fi
      shift 2
      ;;
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    --pause-owners)
      PAUSE_OWNER_DEPLOYMENTS="true"
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage
      exit 1
      ;;
  esac
done

get_cmd=(
  kubectl get pods
  -n "$NAMESPACE"
  --field-selector=status.phase=Failed
  -o custom-columns=NAME:.metadata.name,REASON:.status.reason
  --no-headers
)

if [[ -n "$SELECTOR" ]]; then
  get_cmd+=(-l "$SELECTOR")
fi

if ! pod_lines="$("${get_cmd[@]}")"; then
  echo "Error: failed to list pods from namespace '$NAMESPACE'." >&2
  echo "Check your kubeconfig/context and Kubernetes API availability." >&2
  exit 1
fi

mapfile -t pods < <(
  awk -v reasons="$REASONS" '
    BEGIN {
      split(reasons, arr, ",");
      for (i in arr) {
        gsub(/^[ \t]+|[ \t]+$/, "", arr[i]);
        if (arr[i] != "") allowed[arr[i]] = 1;
      }
    }
    NF >= 2 && ($2 in allowed) { print $1 }
  ' <<< "$pod_lines" | sed '/^$/d'
)

if [[ "${#pods[@]}" -eq 0 ]]; then
  echo "No Failed pods with reasons=[$REASONS] found in namespace '$NAMESPACE'."
  exit 0
fi

echo "Found ${#pods[@]} pod(s) with reasons=[$REASONS] in namespace '$NAMESPACE':"
printf '  - %s\n' "${pods[@]}"

if [[ "$PAUSE_OWNER_DEPLOYMENTS" == "true" ]]; then
  declare -A owner_deployments=()
  for pod in "${pods[@]}"; do
    llm_name="$(
      kubectl get pod "$pod" -n "$NAMESPACE" \
        -o jsonpath='{.metadata.labels.llm\.platform/name}' 2>/dev/null || true
    )"
    if [[ -z "$llm_name" ]]; then
      continue
    fi

    while read -r deploy; do
      [[ -n "$deploy" ]] || continue
      owner_deployments["$deploy"]=1
    done < <(
      kubectl get deploy -n "$NAMESPACE" \
        -l "llm.platform/name=$llm_name,llm.platform/component=inference" \
        -o name --no-headers 2>/dev/null || true
    )
  done

  if [[ "${#owner_deployments[@]}" -eq 0 ]]; then
    echo "No related inference Deployments found to pause."
  else
    echo "Related inference Deployments to pause (replicas=0):"
    for deploy in "${!owner_deployments[@]}"; do
      echo "  - $deploy"
    done

    if [[ "$DRY_RUN" == "false" ]]; then
      for deploy in "${!owner_deployments[@]}"; do
        kubectl scale -n "$NAMESPACE" "$deploy" --replicas=0
      done
    fi
  fi
fi

if [[ "$DRY_RUN" == "true" ]]; then
  echo "Dry-run mode enabled. Nothing was deleted."
  exit 0
fi

kubectl delete pod -n "$NAMESPACE" "${pods[@]}"
echo "Cleanup completed."
