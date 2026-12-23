# Reads the plugin ABI versions from the C headers into CMake variables, so the
# headers stay their only source:
#   LITNICELM_HOOKS_ABI_VERSION, LITNICELM_CORE_GATEWAY_ABI_VERSION,
#   LITNICELM_TRACKING_ABI_VERSION, LITNICELM_BACKEND_ABI_VERSION
function(litnicelm_read_abi_version header macro out_var)
  file(STRINGS "${header}" line REGEX "^#define ${macro} [0-9]+u?$")
  string(REGEX REPLACE "^#define ${macro} ([0-9]+)u?$" "\\1" value "${line}")
  if(NOT value MATCHES "^[0-9]+$")
    message(FATAL_ERROR "no '#define ${macro} <n>' in ${header}")
  endif()
  set(${out_var} "${value}" PARENT_SCOPE)
endfunction()

litnicelm_read_abi_version("${CMAKE_SOURCE_DIR}/include/hooks_plugin_api.h"
    LITNICE_HOOKS_ABI_VERSION LITNICELM_HOOKS_ABI_VERSION)
litnicelm_read_abi_version("${CMAKE_SOURCE_DIR}/include/litnice_core_gateway.h"
    LITNICE_CORE_GATEWAY_ABI_VERSION LITNICELM_CORE_GATEWAY_ABI_VERSION)
litnicelm_read_abi_version("${CMAKE_SOURCE_DIR}/include/tracking_plugin_api.h"
    LITNICE_TRACKING_ABI_VERSION LITNICELM_TRACKING_ABI_VERSION)
litnicelm_read_abi_version("${CMAKE_SOURCE_DIR}/include/backend_plugin_api.h"
    LITNICE_BACKEND_ABI_VERSION LITNICELM_BACKEND_ABI_VERSION)
