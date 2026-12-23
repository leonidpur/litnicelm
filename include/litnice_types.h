// Copyright 2026 Leonid Purgalin
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// https://github.com/leonidpur/litnicelm
#pragma once

// Values shared by the C plugin ABIs (docs/PLUGINS.md): the device and dtype
// ids carried by TensorViewStruct (device_id, dtype_id) and by the ABI calls
// that take or return a device or a dtype. They equal the program's own Device
// and DType enums and never change.

#define LITNICE_DEVICE_CPU 0u
#define LITNICE_DEVICE_GPU 1u

#define LITNICE_DTYPE_F32 0u  /* 4-byte IEEE float */
#define LITNICE_DTYPE_I32 1u  /* 4-byte signed integer (token ids, targets) */
#define LITNICE_DTYPE_BF16 2u /* bfloat16: the upper 16 bits of an F32 */
