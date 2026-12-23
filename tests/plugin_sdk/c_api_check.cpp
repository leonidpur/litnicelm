/* Copyright 2026 Leonid Purgalin
 * SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
 * https://github.com/leonidpur/litnicelm */

/* Every header of Litnicelm::plugin_c_api, included as C++ (tests/plugin_sdk). */
#include "backend_plugin_api.h"
#include "hooks_plugin_api.h"
#include "litnice_core_gateway.h"
#include "litnice_types.h"
#include "tracking_plugin_api.h"
#include "litnicelm_utils/plugin_log_c.h"
#include "litnicelm_utils/tensor_view_struct.h"

int c_api_check_abi_cxx() {
  return (int)(LITNICE_HOOKS_ABI_VERSION + LITNICE_CORE_GATEWAY_ABI_VERSION +
               LITNICE_TRACKING_ABI_VERSION + LITNICELM_LOG_HISTORY +
               (unsigned)sizeof(TensorViewStruct) + (unsigned)sizeof(HooksPluginApiV2) +
               LITNICE_BACKEND_ABI_VERSION + (unsigned)sizeof(LitniceBackendApiV1));
}
