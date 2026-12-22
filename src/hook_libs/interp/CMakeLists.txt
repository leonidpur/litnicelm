# The interp forward-hook plugin (docs/HOOKS.md): residual-stream capture,
# loaded by `infer` / `infer_batch --hooks`. Backend-agnostic: device work goes
# through the host's HooksServicesV1.
add_library(litnice_hooks_interp SHARED
    interp_plugin.cpp
    residual_capture.cpp
    hook_spec.cpp
    capture_writer.cpp
)

target_include_directories(litnice_hooks_interp PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(litnice_hooks_interp PRIVATE litnicelm_utils)

set_target_properties(litnice_hooks_interp PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
