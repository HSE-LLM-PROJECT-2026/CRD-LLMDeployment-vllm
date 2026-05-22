#!/bin/bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

DOCKERFILE_PATH="${DOCKERFILE_PATH:-$PROJECT_DIR/Dockerfile}"
BUILD_CONTEXT="${BUILD_CONTEXT:-$PROJECT_DIR}"
DOCKERHUB_USERNAME="${DOCKERHUB_USERNAME:-awesomecosmonaut}"
IMAGE_NAME="${IMAGE_NAME:-llmdeployment-vllm-controller}"
IMAGE_REPOSITORY="${IMAGE_REPOSITORY:-$DOCKERHUB_USERNAME/$IMAGE_NAME}"
IMAGE_TAG="${IMAGE_TAG:-latest}"

log() {
  echo "[llmdeployment-vllm-controller] $*"
}

need_cmd() {
  command -v "$1" >/dev/null 2>&1 || {
    echo "[llmdeployment-vllm-controller] ERROR: command not found: $1" >&2
    exit 1
  }
}

need_cmd docker

[[ -f "$DOCKERFILE_PATH" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: Dockerfile not found: $DOCKERFILE_PATH" >&2
  exit 1
}

[[ -d "$BUILD_CONTEXT" ]] || {
  echo "[llmdeployment-vllm-controller] ERROR: build context not found: $BUILD_CONTEXT" >&2
  exit 1
}

IMAGE="$IMAGE_REPOSITORY:$IMAGE_TAG"

log "Building image: $IMAGE"
docker build -f "$DOCKERFILE_PATH" -t "$IMAGE" "$BUILD_CONTEXT"

log "Pushing image: $IMAGE"
docker push "$IMAGE"

log "Done."
