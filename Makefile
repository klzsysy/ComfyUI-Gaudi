# SPDX-License-Identifier: GPL-3.0
# Convenience Makefile for building, verifying, and pushing the Intel Gaudi2
# ComfyUI-Gaudi Docker image and local Gaudi2 TPC-C kernels.
#
# Optional local overrides (gitignored): create `.make.env` in the repo root, e.g.:
#   IMAGE = docker.io/klzsysy/comfyui-gaudi
#   STAGING_IMAGE = my.internal.registry/gaudi/comfyui-gaudi
#   PIP_INDEX_URL = https://mirrors.sustech.edu.cn/pypi/web/simple

-include .make.env

DOCKER             ?= docker
DOCKERFILE         ?= Dockerfile.gaudi2
IMAGE              ?= docker.io/klzsysy/comfyui-gaudi
STAGING_IMAGE      ?=
EXTRA_IMAGES       ?=
COMFYUI_VERSION    ?= $(shell sed -n 's/^__version__ = "\([^"]*\)"/\1/p' comfyui_version.py)
TAG                ?= v$(COMFYUI_VERSION)
GAUDI_SUFFIX       ?= gaudi2-1.24.2
ALSO_LATEST        ?= 1
BASE_IMAGE         ?= intel/gaudi-pytorch-installer:1.24.2-481-ptfork-2.13.0-ubuntu24.04
PIP_INDEX_URL      ?= https://mirrors.cloud.tencent.com/pypi/simple
BUILD_GAUDI_TPC    ?= 1
EXTRA_PIP_PACKAGES ?=
DOCKER_BUILD_FLAGS ?=
PYTHON             ?= python3

TAG_LIST := $(TAG)
ifneq ($(strip $(GAUDI_SUFFIX)),)
TAG_LIST += $(TAG)-$(GAUDI_SUFFIX)
endif
ifeq ($(ALSO_LATEST),1)
TAG_LIST += latest
endif

PRIMARY_REF  := $(IMAGE):$(TAG)
PUBLIC_TAGS  := $(foreach s,$(TAG_LIST),$(IMAGE):$(s))
STAGING_TAGS := $(if $(strip $(STAGING_IMAGE)),$(foreach s,$(TAG_LIST),$(STAGING_IMAGE):$(s)))
EXTRA_TAGS   := $(foreach r,$(EXTRA_IMAGES),$(foreach s,$(TAG_LIST),$(r):$(s)))
ALL_TAGS     := $(PUBLIC_TAGS) $(STAGING_TAGS) $(EXTRA_TAGS)
TAG_ARGS     := $(foreach t,$(ALL_TAGS),-t $(t))

.DEFAULT_GOAL := help

.PHONY: help build docker-build verify docker-verify tag push push-staging push-public docker-push release docker-release kernels test

help:
	@echo "ComfyUI-Gaudi build & release targets:"
	@echo "  make build          Build Docker image ($(TAG_LIST))"
	@echo "  make verify         Run offline sanity checks inside the built Docker image"
	@echo "  make tag            Re-tag $(PRIMARY_REF) onto all configured tags"
	@echo "  make push-staging   Push STAGING_IMAGE tags only (fast internal validation)"
	@echo "  make push-public    Push IMAGE (Docker Hub) tags only (after validation)"
	@echo "  make push           Push all configured tags (PUBLIC + STAGING + EXTRA)"
	@echo "  make release        One-command build -> verify -> push"
	@echo "  make kernels        Build 33 Gaudi2 TPC-C kernels locally"
	@echo "  make test           Run HPU unit tests locally"
	@echo ""
	@echo "Overridable variables (or set in gitignored .make.env):"
	@echo "  IMAGE=$(IMAGE)"
	@echo "  STAGING_IMAGE=$(STAGING_IMAGE)"
	@echo "  EXTRA_IMAGES=$(EXTRA_IMAGES)"
	@echo "  COMFYUI_VERSION=$(COMFYUI_VERSION)  TAG=$(TAG)  GAUDI_SUFFIX=$(GAUDI_SUFFIX)  ALSO_LATEST=$(ALSO_LATEST)"
	@echo "  TAG_LIST=$(TAG_LIST)"
	@echo "  BASE_IMAGE=$(BASE_IMAGE)"
	@echo "  PIP_INDEX_URL=$(PIP_INDEX_URL)"
	@echo "  BUILD_GAUDI_TPC=$(BUILD_GAUDI_TPC)  DOCKER_BUILD_FLAGS=$(DOCKER_BUILD_FLAGS)"

docker-build: build
build:
	@echo "[Makefile] Building $(ALL_TAGS)"
	$(DOCKER) build \
		-f $(DOCKERFILE) \
		--build-arg BASE_IMAGE="$(BASE_IMAGE)" \
		--build-arg COMFYUI_VERSION="$(COMFYUI_VERSION)" \
		--build-arg PIP_INDEX_URL="$(PIP_INDEX_URL)" \
		--build-arg BUILD_GAUDI_TPC="$(BUILD_GAUDI_TPC)" \
		--build-arg EXTRA_PIP_PACKAGES="$(EXTRA_PIP_PACKAGES)" \
		$(DOCKER_BUILD_FLAGS) \
		$(TAG_ARGS) \
		.
	@set -e; \
	for t in $(ALL_TAGS); do \
		$(DOCKER) image inspect "$$t" --format "{{.Id}}  $$t  ({{.Architecture}})" | sed 's/^sha256://'; \
	done

tag:
	@set -e; \
	for t in $(ALL_TAGS); do \
		if [ "$$t" != "$(PRIMARY_REF)" ]; then \
			echo "[Makefile] Tagging $(PRIMARY_REF) -> $$t"; \
			$(DOCKER) tag "$(PRIMARY_REF)" "$$t"; \
		fi; \
	done

docker-verify: verify
verify:
	@echo "[Makefile] Verifying $(PRIMARY_REF) ..."
	$(DOCKER) run --rm --entrypoint bash "$(PRIMARY_REF)" -c '\
		set -euo pipefail; \
		bash -n /workspace/ComfyUI-Gaudi/scripts/gaudi/docker-entrypoint.sh; \
		bash -n /workspace/ComfyUI-Gaudi/scripts/gaudi/start.sh; \
		python3 /workspace/ComfyUI-Gaudi/scripts/gaudi/build_qwen35_tpc.py --check; \
		python3 -c "\
import sys; \
import torch, torchvision, habana_frameworks.torch, comfyui_manager, uv; \
sys.path.insert(0, \"/workspace/ComfyUI-Gaudi\"); \
sys.path.insert(0, \"/workspace/ComfyUI-Gaudi/scripts/gaudi\"); \
import comfyui_version, build_qwen35_tpc; \
assert len(build_qwen35_tpc.KERNELS) == 33, len(build_qwen35_tpc.KERNELS); \
print(f\"[verify] OK: ComfyUI={comfyui_version.__version__} torch={torch.__version__} tv={torchvision.__version__} kernels={len(build_qwen35_tpc.KERNELS)}\"); \
"; \
		ls -lh /workspace/ComfyUI-Gaudi/build/hpu/libcomfy_qwen35_tpc.so \
		       /workspace/ComfyUI-Gaudi/build/hpu/comfy_qwen35_tpc_bridge.so \
		       /workspace/ComfyUI-Gaudi/build/hpu/qwen35_tpc.fingerprint; \
	'

push-staging:
	@if [ -z "$(strip $(STAGING_TAGS))" ]; then \
		echo "[Makefile] ERROR: STAGING_IMAGE is empty. Pass STAGING_IMAGE=<registry/repo> or set it in .make.env." >&2; \
		exit 1; \
	fi
	@set -e; \
	for t in $(STAGING_TAGS); do \
		echo "[Makefile] Pushing staging $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

push-public:
	@set -e; \
	for t in $(PUBLIC_TAGS); do \
		echo "[Makefile] Pushing public $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

docker-push: push
push:
	@set -e; \
	for t in $(ALL_TAGS); do \
		echo "[Makefile] Pushing $$t ..."; \
		$(DOCKER) push "$$t"; \
	done

docker-release: release
release: build verify push
	@echo "[Makefile] Release complete: $(ALL_TAGS)"

kernels:
	PT_HPU_LAZY_MODE=0 $(PYTHON) scripts/gaudi/build_qwen35_tpc.py --ensure
	$(PYTHON) scripts/gaudi/build_qwen35_tpc.py --check

test:
	PT_HPU_LAZY_MODE=0 \
	GC_KERNEL_PATH="/usr/lib/habanalabs/libtpc_kernels.so:$(CURDIR)/build/hpu/libcomfy_qwen35_tpc.so" \
	pytest -q tests-unit/comfy_test/hpu_*.py tests-unit/comfy_test/model_management_test.py
