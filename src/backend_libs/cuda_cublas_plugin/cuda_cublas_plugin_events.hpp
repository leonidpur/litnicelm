// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm

#pragma once

// Events logged by the CUDA/cuBLAS backend plugin, through plugin_log.
// Names are "cuda_cublas_plugin.<event>".

#include <litnicelm_utils/plugin_log.h>

namespace cuda_cublas_plugin_events {

// cudnn_attention.cpp
inline constexpr EventDef kCudnnPlanChosen{"cuda_cublas_plugin.cudnn_plan_chosen",
                                           EventType::Info,
                                           "cuda_cublas_plugin: cuDNN"};

// cublaslt_linear.cpp: once per plan (epilogue, types, shape), whether
// cuBLASLt runs it or every call with that plan falls back to the GEMM and
// an elementwise kernel.
inline constexpr EventDef kLtPlan{"cuda_cublas_plugin.cublaslt_plan",
                                  EventType::Info,
                                  "cuda_cublas_plugin: cuBLASLt"};

} // namespace cuda_cublas_plugin_events
