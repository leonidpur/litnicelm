# The out-of-tree plugin SDK (docs/PLUGINS.md, "Building plugins out of
# tree"): `cmake --install build --prefix <dir>` installs
#   include/litnicelm/c_api/   the C plugin ABI headers (Litnicelm::plugin_c_api)
#   include/litnicelm/utils/   the C++ litnicelm_utils headers (Litnicelm::utils)
#   lib/litnicelm/             the litnicelm host, liblitnicelm_utils.so, the
#                              default journal sink and the backend plugins
#   lib/cmake/LitnicelmPluginSDK/  find_package(LitnicelmPluginSDK)
# Headers are listed one by one: nothing is installed by accident.

include(${CMAKE_CURRENT_LIST_DIR}/abi_versions.cmake)

set(_sdk_utils_dir ${CMAKE_SOURCE_DIR}/src/litnicelm_utils/include/litnicelm_utils)

# Plain C, the whole ABI a plugin may rely on across public commits.
set(LITNICELM_SDK_C_API_HEADERS
    ${CMAKE_SOURCE_DIR}/include/backend_plugin_api.h
    ${CMAKE_SOURCE_DIR}/include/hooks_plugin_api.h
    ${CMAKE_SOURCE_DIR}/include/litnice_core_gateway.h
    ${CMAKE_SOURCE_DIR}/include/litnice_types.h
    ${CMAKE_SOURCE_DIR}/include/tracking_plugin_api.h)
set(LITNICELM_SDK_C_API_UTILS_HEADERS
    ${_sdk_utils_dir}/tensor_view_struct.h
    ${_sdk_utils_dir}/plugin_log_c.h)
# C++, for the public plugins; rebuilt against each public commit.
set(LITNICELM_SDK_UTILS_HEADERS
    ${_sdk_utils_dir}/assert.hpp
    ${_sdk_utils_dir}/bf16.hpp
    ${_sdk_utils_dir}/checks.hpp
    ${_sdk_utils_dir}/device.hpp
    ${_sdk_utils_dir}/dtype.hpp
    ${_sdk_utils_dir}/format_utils.hpp
    ${_sdk_utils_dir}/hash_utils.hpp
    ${_sdk_utils_dir}/json_utils.hpp
    ${_sdk_utils_dir}/layout_slice.hpp
    ${_sdk_utils_dir}/log.hpp
    ${_sdk_utils_dir}/parse_utils.hpp
    ${_sdk_utils_dir}/path_expander.hpp
    ${_sdk_utils_dir}/plugin_log.h
    ${_sdk_utils_dir}/process_run_id.hpp
    ${_sdk_utils_dir}/shape.hpp
    ${_sdk_utils_dir}/string_utils.hpp
    ${_sdk_utils_dir}/text_io.hpp
    ${_sdk_utils_dir}/view_geometry.hpp)

# A header added to litnicelm_utils must be placed in one of the lists.
file(GLOB _sdk_present RELATIVE ${_sdk_utils_dir} ${_sdk_utils_dir}/*.h ${_sdk_utils_dir}/*.hpp)
set(_sdk_listed)
foreach(h IN LISTS LITNICELM_SDK_C_API_UTILS_HEADERS LITNICELM_SDK_UTILS_HEADERS)
  get_filename_component(n ${h} NAME)
  list(APPEND _sdk_listed ${n})
endforeach()
foreach(n IN LISTS _sdk_present)
  if(NOT n IN_LIST _sdk_listed)
    message(FATAL_ERROR "cmake/plugin_sdk.cmake: litnicelm_utils/${n} is in no "
                        "SDK header list (C API or C++ utils)")
  endif()
endforeach()

install(FILES ${LITNICELM_SDK_C_API_HEADERS}
        DESTINATION include/litnicelm/c_api COMPONENT plugin_sdk)
install(FILES ${LITNICELM_SDK_C_API_UTILS_HEADERS}
        DESTINATION include/litnicelm/c_api/litnicelm_utils COMPONENT plugin_sdk)
install(FILES ${LITNICELM_SDK_UTILS_HEADERS}
        DESTINATION include/litnicelm/utils/litnicelm_utils COMPONENT plugin_sdk)

# The host and its runtime libraries in one directory: the executable finds
# liblitnicelm_utils.so through $ORIGIN, and the journal sink next to itself.
set(_sdk_runtime_targets litnicelm litnicelm_utils litnice_tracking_journal
                         litnice_backend_cpu)
foreach(t litnice_backend_openblas_plugin litnice_backend_cublas_plugin)
  if(TARGET ${t})
    list(APPEND _sdk_runtime_targets ${t})
  endif()
endforeach()
set_target_properties(${_sdk_runtime_targets} PROPERTIES
    INSTALL_RPATH "$ORIGIN"
    INSTALL_RPATH_USE_LINK_PATH TRUE)
install(TARGETS ${_sdk_runtime_targets}
        RUNTIME DESTINATION lib/litnicelm COMPONENT plugin_sdk
        LIBRARY DESTINATION lib/litnicelm COMPONENT plugin_sdk)

set(_sdk_cmake_dir lib/cmake/LitnicelmPluginSDK)
configure_file(${CMAKE_CURRENT_LIST_DIR}/LitnicelmPluginSDKConfig.cmake.in
               ${CMAKE_BINARY_DIR}/LitnicelmPluginSDKConfig.cmake @ONLY)
install(FILES ${CMAKE_BINARY_DIR}/LitnicelmPluginSDKConfig.cmake
        DESTINATION ${_sdk_cmake_dir} COMPONENT plugin_sdk)
# The commit is taken when installing, not when configuring.
install(CODE "
  set(SRC \"${CMAKE_SOURCE_DIR}\")
  set(OUT \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${_sdk_cmake_dir}/LitnicelmPluginSDKCommit.cmake\")
  include(\"${CMAKE_CURRENT_LIST_DIR}/sdk_commit.cmake\")
" COMPONENT plugin_sdk)
