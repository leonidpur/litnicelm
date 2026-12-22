# Consumer of the installed plugin SDK (tests/plugin_sdk_test.sh): builds the
# test plugins from a copy of their sources, with
# find_package(LitnicelmPluginSDK) as the only way to the engine's headers.
cmake_minimum_required(VERSION 3.16)
project(litnicelm_plugin_sdk_consumer LANGUAGES C CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(LitnicelmPluginSDK REQUIRED COMPONENTS c_api utils)
foreach(v LITNICELM_HOOKS_ABI_VERSION LITNICELM_CORE_GATEWAY_ABI_VERSION
          LITNICELM_TRACKING_ABI_VERSION LITNICELM_SDK_COMMIT LITNICELM_EXECUTABLE)
  if("${${v}}" STREQUAL "")
    message(FATAL_ERROR "the SDK does not set ${v}")
  endif()
  message(STATUS "${v} = ${${v}}")
endforeach()

# The fake hooks plugins of tests/hooks_e2e.sh, with the C API alone.
foreach(variant fake fake_bad_abi fake_nosym)
  add_library(litnice_hooks_${variant} SHARED fake_hooks_plugin.cpp)
  target_link_libraries(litnice_hooks_${variant} PRIVATE Litnicelm::plugin_c_api)
endforeach()
target_compile_definitions(litnice_hooks_fake_bad_abi PRIVATE FAKE_ABI=999u)
target_compile_definitions(litnice_hooks_fake_nosym PRIVATE FAKE_NO_SYMBOL)

# A C++ plugin on Litnicelm::utils (plugin_log.h, liblitnicelm_utils.so).
add_library(litnicelm_fake_log_plugin SHARED fake_log_plugin.cpp)
target_link_libraries(litnicelm_fake_log_plugin PRIVATE Litnicelm::utils)

# The C API headers compile as C99 and as C++ with only plugin_c_api.
add_library(c_api_check_c OBJECT c_api_check.c)
set_target_properties(c_api_check_c PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON
                                               C_EXTENSIONS OFF)
target_compile_options(c_api_check_c PRIVATE -Wall -Wextra -Werror -pedantic)
target_link_libraries(c_api_check_c PRIVATE Litnicelm::plugin_c_api)
add_library(c_api_check_cxx OBJECT c_api_check.cpp)
target_compile_options(c_api_check_cxx PRIVATE -Wall -Wextra -Werror)
target_link_libraries(c_api_check_cxx PRIVATE Litnicelm::plugin_c_api)
