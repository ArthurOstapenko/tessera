# Multi-stage build for tesserax.
# The runtime image ships CUDA NVRTC on amd64 and arm64, and adds the
# AMD HIP runtime on amd64. The binary selects CUDA, ROCm, or CPU at
# run time.
ARG ROCM_VERSION=7.2

# The Rust version matches rust-toolchain.toml.
FROM rust:1.99.1-bookworm AS builder
ARG TESSERA_COMMIT

WORKDIR /src
COPY . .
# target/ stays in a build cache, so the layer holds only the binary.
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/target \
    TESSERA_COMMIT="$TESSERA_COMMIT" \
    cargo build --locked --release -p tessera-cli --bin tesserax --features cuda,rocm \
    && cp target/release/tesserax /usr/local/bin/tesserax

# The NVIDIA driver comes from the host through the container runtime.
# The base image has no CUDA libraries, so this stage adds NVRTC and
# InfiniBand verbs.
FROM nvidia/cuda:13.0.1-base-ubuntu24.04 AS runtime-base

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates cuda-nvrtc-13-0 libibverbs1 ibverbs-providers \
    && rm -rf /var/lib/apt/lists/*

FROM runtime-base AS runtime-arm64

# AMD publishes ROCm packages for amd64 only. hip-runtime-amd holds the
# HIP runtime and hiprtc, which tesserax opens at run time.
FROM runtime-base AS runtime-amd64
ARG ROCM_VERSION

ADD --chmod=644 https://repo.radeon.com/rocm/rocm.gpg.key /etc/apt/keyrings/rocm.asc
RUN echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.asc] https://repo.radeon.com/rocm/apt/${ROCM_VERSION} noble main" \
        > /etc/apt/sources.list.d/rocm.list \
    && apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends hip-runtime-amd \
    && rm -rf /var/lib/apt/lists/* \
    && echo /opt/rocm/lib > /etc/ld.so.conf.d/rocm.conf \
    && ldconfig

FROM runtime-${TARGETARCH} AS runtime-arch

EXPOSE 8080
ENTRYPOINT ["tesserax"]

# Packages a prebuilt binary from --build-context bin=<dir>.
FROM runtime-arch AS prebuilt

COPY --from=bin /tesserax /usr/local/bin/tesserax

FROM runtime-arch AS runtime

COPY --from=builder /usr/local/bin/tesserax /usr/local/bin/tesserax
