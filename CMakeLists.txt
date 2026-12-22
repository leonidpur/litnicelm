cmake_minimum_required(VERSION 3.16)
project(litnicelm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# --- 1. Dependencies ---
find_package(PkgConfig REQUIRED)
# pkg-config will now find these since we installed protobuf-lite and libsentencepiece-dev
pkg_check_modules(SPM REQUIRED sentencepiece)

# --- 2. Source Discovery ---

# Main executable source lives under src/
set(MAIN_SOURCE "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp")

# Group your other sources
file(GLOB MODEL_SOURCES CONFIGURE_DEPENDS
    src/model/*.cpp
    src/model/algo/*.cpp
    src/model/algo/attention/*.cpp
    src/model/algo/attention/core/*.cpp
    src/model/algo/attention/projection/*.cpp
    src/model/algo/composition/*.cpp
    src/model/algo/ffn/*.cpp
    src/model/algo/optimizer/*.cpp
    src/model/algo/output_head/*.cpp
    src/model/algo/position_encoding/*.cpp
    src/model/memory/*.cpp
    src/model/backend/*.cpp
    src/observers/*.cpp
    src/training_session_controller_components/*.cpp
    src/tracking/*.cpp
    src/hooks/*.cpp
    src/plugin_support/*.cpp
    src/profiling/*.cpp
    src/config/*.cpp
    src/utils/*.cpp
    src/export/*.cpp
    src/logging_setup/*.cpp
)
list(REMOVE_ITEM MODEL_SOURCES
    ${CMAKE_CURRENT_SOURCE_DIR}/src/model/backend/backend_plugin_cpu.cpp
)

file(GLOB TOKENIZER_SOURCES CONFIGURE_DEPENDS
    src/tokenizer/*.cpp
)

# --- 3. Build Targets ---

# Utilities shared by the program and its plugins: logging, checks and the
# process run id. A shared library, so that the executable and every plugin
# use one logger, one checker and one run id.
add_library(litnicelm_utils SHARED
    src/litnicelm_utils/log.cpp
    src/litnicelm_utils/checks.cpp
    src/litnicelm_utils/process_run_id.cpp
)
target_include_directories(litnicelm_utils PUBLIC src/litnicelm_utils/include)
set_target_properties(litnicelm_utils PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

# Build core library
add_library(litnice_core STATIC 
    ${MODEL_SOURCES} 
    ${TOKENIZER_SOURCES}
)

target_include_directories(litnice_core PRIVATE 
    include 
    src/model 
    src/model/algo
    src/model/memory
    src/observers
    src/training_session_controller_components
    src/tracking
    src/hooks
    src/plugin_support
    src/profiling
    src/config
    src/utils
    src/tokenizer
    src/export
    src/logging_setup
    ${SPM_INCLUDE_DIRS}
)

# Git commit and dirty flag of this build, recorded by experiment tracking.
add_custom_target(litnice_build_info
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}
            -DOUT=${CMAKE_BINARY_DIR}/generated/build_info.hpp
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/build_info.cmake
    BYPRODUCTS ${CMAKE_BINARY_DIR}/generated/build_info.hpp
)
add_dependencies(litnice_core litnice_build_info)
target_include_directories(litnice_core PRIVATE ${CMAKE_BINARY_DIR}/generated)

# Link SentencePiece to the core library
target_link_libraries(litnice_core PRIVATE ${SPM_LIBRARIES})
target_link_libraries(litnice_core PRIVATE dl)
target_link_libraries(litnice_core PUBLIC litnicelm_utils)
target_compile_definitions(litnice_core PRIVATE LITNICELM_HAVE_SENTENCEPIECE=1)

add_library(litnice_backend_cpu SHARED
    src/model/backend/device_backend.cpp
    src/model/backend/backend_observer.cpp
    src/model/backend/observed_backend.cpp
    src/model/backend/backend_plugin_cpu.cpp
)
target_include_directories(litnice_backend_cpu PRIVATE
    include
    src/model
    src/model/algo
    src/model/memory
    src/config
    src/utils
)
target_link_libraries(litnice_backend_cpu PRIVATE dl litnicelm_utils)
set_target_properties(litnice_backend_cpu PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)

add_subdirectory(src/backend_libs/openblas_plugin)
add_subdirectory(src/backend_libs/cuda_cublas_plugin)
add_subdirectory(src/tracking_libs/journal)
add_subdirectory(src/tracking_libs/runs)
add_subdirectory(src/tracking_libs/tensorboard)
add_subdirectory(src/hook_libs/interp)

# Build main executable using the path-referenced main.cpp
add_executable(litnicelm ${MAIN_SOURCE})
target_include_directories(litnicelm PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/observers
    src/tracking
    src/profiling
    src/tokenizer
    src/logging_setup
    ${SPM_INCLUDE_DIRS}
)
target_link_libraries(litnicelm PRIVATE litnice_core)
# Loaded at runtime from the executable's directory when no tracking sinks are
# configured.
add_dependencies(litnicelm litnice_tracking_journal)

# Op-level tests, run once per available backend plugin: ctest --test-dir build
enable_testing()
add_executable(litnice_rope_test tests/rope_ops_test.cpp)
target_include_directories(litnice_rope_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
)
target_link_libraries(litnice_rope_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME rope_ops_${plugin}
             COMMAND litnice_rope_test $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# KV-cached attention (prefill + decode) against FP64 and the unfused core.
add_executable(litnice_kv_cache_attention_test tests/kv_cache_attention_test.cpp)
target_include_directories(litnice_kv_cache_attention_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/observers
    src/profiling
    src/tracking)
target_link_libraries(litnice_kv_cache_attention_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME kv_cache_attention_${plugin}
             COMMAND litnice_kv_cache_attention_test $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# Teacher-forced KV-cache check on a trained model (run by hand: needs a
# checkpoint and a tokenized dataset).
add_executable(litnice_kv_cache_teacher_forced tests/kv_cache_teacher_forced.cpp)
target_include_directories(litnice_kv_cache_teacher_forced PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/tokenizer
    src/observers
    src/profiling
    src/tracking)
target_link_libraries(litnice_kv_cache_teacher_forced PRIVATE litnice_core)

# Attention-core node contracts: PyTorch goldens, finite differences (CPU),
# variants against the unfused core.
add_executable(litnice_attention_core_test tests/attention_core_contract_test.cpp)
target_include_directories(litnice_attention_core_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/observers
    src/profiling
    src/tracking)
target_link_libraries(litnice_attention_core_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME attention_core_${plugin}
             COMMAND litnice_attention_core_test $<TARGET_FILE:${plugin}>
                     ${CMAKE_SOURCE_DIR}/tests/golden/attention_core.json)
  endif()
endforeach()

# Host F32 <-> BF16 conversion.
add_executable(litnicelm_bf16_test tests/bf16_test.cpp)
target_link_libraries(litnicelm_bf16_test PRIVATE litnicelm_utils)
add_test(NAME bf16 COMMAND litnicelm_bf16_test)

# Every backend op, through the plugin API, against DefaultCpuBackend.
add_executable(litnice_backend_ops_test tests/backend_ops_test.cpp)
target_include_directories(litnice_backend_ops_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/memory
    src/profiling
)
target_link_libraries(litnice_backend_ops_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin)
  if(TARGET ${plugin})
    add_test(NAME backend_ops_${plugin}
             COMMAND litnice_backend_ops_test $<TARGET_FILE:${plugin}>)
  endif()
endforeach()
# CUDA also compares its _f32 and _bf16act kernels.
if(TARGET litnice_backend_cublas_plugin)
  add_test(NAME backend_ops_litnice_backend_cublas_plugin
           COMMAND litnice_backend_ops_test
                   $<TARGET_FILE:litnice_backend_cublas_plugin> --bf16act)
endif()

# _f32 vs _bf16act timings per op (a tool, not a test).
add_executable(litnice_variant_bench tests/variant_bench.cpp)
target_include_directories(litnice_variant_bench PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/memory
)
target_link_libraries(litnice_variant_bench PRIVATE litnice_core)

# Every F32 and BF16 bit pattern through the CUDA cast vs the host
# conversion. Slow: excluded by `ctest -LE slow`.
if(TARGET litnice_backend_cublas_plugin)
  add_executable(litnice_cast_exhaustive_test tests/cast_exhaustive_test.cpp)
  target_include_directories(litnice_cast_exhaustive_test PRIVATE
      include
      src/config
      src/utils
      src/model
      src/model/memory
  )
  target_link_libraries(litnice_cast_exhaustive_test PRIVATE litnice_core)
  add_test(NAME cast_exhaustive_litnice_backend_cublas_plugin
           COMMAND litnice_cast_exhaustive_test
                   $<TARGET_FILE:litnice_backend_cublas_plugin>)
  set_tests_properties(cast_exhaustive_litnice_backend_cublas_plugin
                       PROPERTIES LABELS slow TIMEOUT 1800)
endif()

# Resolved-config YAML dump must load back to the same config.
add_executable(litnice_config_yaml_test tests/config_yaml_roundtrip_test.cpp)
target_include_directories(litnice_config_yaml_test PRIVATE
    include
    src/config
    src/utils
)
target_link_libraries(litnice_config_yaml_test PRIVATE litnice_core)
file(GLOB CHECKED_IN_CONFIGS ${CMAKE_CURRENT_SOURCE_DIR}/conf/*.yaml)
list(REMOVE_ITEM CHECKED_IN_CONFIGS ${CMAKE_CURRENT_SOURCE_DIR}/conf/logging.yaml)
add_test(NAME config_yaml_roundtrip
         COMMAND litnice_config_yaml_test
                 ${CMAKE_CURRENT_BINARY_DIR}/config_yaml_test_tmp
                 ${CHECKED_IN_CONFIGS})

# ${LITNICELM_WORK_ROOT} expansion in config path values.
add_executable(litnice_config_work_root_test tests/config_work_root_test.cpp)
target_include_directories(litnice_config_work_root_test PRIVATE include)
target_link_libraries(litnice_config_work_root_test PRIVATE litnice_core)
add_test(NAME config_work_root
         COMMAND litnice_config_work_root_test
                 ${CMAKE_CURRENT_BINARY_DIR}/config_work_root_test_tmp
                 ${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cpu.yaml)

# TensorBoard event encoding against published CRC-32C / protobuf vectors.
add_executable(litnice_tfevents_test tests/tfevents_test.cpp)
target_include_directories(litnice_tfevents_test PRIVATE
    src/tracking_libs/tensorboard
)
add_test(NAME tfevents_encoding COMMAND litnice_tfevents_test)

# Convergence rules (target, patience, non-finite) and their saved state.
add_executable(litnice_convergence_monitor_test tests/convergence_monitor_test.cpp)
target_include_directories(litnice_convergence_monitor_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/memory
    src/observers
    src/training_session_controller_components
)
target_link_libraries(litnice_convergence_monitor_test PRIVATE litnice_core)
add_test(NAME convergence_monitor COMMAND litnice_convergence_monitor_test)

# Tokenizer fingerprint: only the tokenizer's own files in artifacts_dir count.
add_executable(litnice_tokenizer_fingerprint_test tests/tokenizer_fingerprint_test.cpp)
target_include_directories(litnice_tokenizer_fingerprint_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/tokenizer
)
target_link_libraries(litnice_tokenizer_fingerprint_test PRIVATE litnice_core)
add_test(NAME tokenizer_fingerprint
         COMMAND litnice_tokenizer_fingerprint_test
                 ${CMAKE_CURRENT_BINARY_DIR}/tokenizer_fingerprint_test_tmp)

# Run sidecar: the one-line and key=value formats, malformed and missing.
add_executable(litnice_run_sidecar_test tests/run_sidecar_test.cpp)
target_include_directories(litnice_run_sidecar_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/training_session_controller_components
)
target_link_libraries(litnice_run_sidecar_test PRIVATE litnice_core)
add_test(NAME run_sidecar
         COMMAND litnice_run_sidecar_test ${CMAKE_CURRENT_BINARY_DIR}/run_sidecar_test_tmp)

# Train mode policy: each mode's exit conditions before anything is loaded.
add_executable(litnice_train_mode_policy_test tests/train_mode_policy_test.cpp)
target_include_directories(litnice_train_mode_policy_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/training_session_controller_components
)
target_link_libraries(litnice_train_mode_policy_test PRIVATE litnice_core)
add_test(NAME train_mode_policy
         COMMAND litnice_train_mode_policy_test
                 ${CMAKE_CURRENT_BINARY_DIR}/train_mode_policy_test_tmp)

# Learning-rate schedule: constant, cosine warmup and decay.
add_executable(litnice_learning_rate_schedule_test tests/learning_rate_schedule_test.cpp)
target_include_directories(litnice_learning_rate_schedule_test PRIVATE
    include
    src/config
    src/training_session_controller_components
)
target_link_libraries(litnice_learning_rate_schedule_test PRIVATE litnice_core)
add_test(NAME learning_rate_schedule COMMAND litnice_learning_rate_schedule_test)

# Precision presets: config parsing, the fp32 table, and the capability
# check on every backend plugin.
add_executable(litnice_precision_policy_test tests/precision_policy_test.cpp)
target_include_directories(litnice_precision_policy_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/memory
)
target_link_libraries(litnice_precision_policy_test PRIVATE litnice_core)
set(PRECISION_POLICY_TEST_PLUGINS)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    list(APPEND PRECISION_POLICY_TEST_PLUGINS $<TARGET_FILE:${plugin}>)
  endif()
endforeach()
add_test(NAME precision_policy
         COMMAND litnice_precision_policy_test
                 ${CMAKE_CURRENT_BINARY_DIR}/precision_policy_test_tmp
                 ${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cpu.yaml
                 ${PRECISION_POLICY_TEST_PLUGINS})

# Compute weights: fp32 aliases the parameters; the BF16 layout holds the
# GEMM weights; the sync rounds each parameter to its BF16 compute weight.
add_executable(litnice_compute_weights_test tests/compute_weights_test.cpp)
target_include_directories(litnice_compute_weights_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
)
target_link_libraries(litnice_compute_weights_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME compute_weights_${plugin}
             COMMAND litnice_compute_weights_test
                     ${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cpu.yaml
                     $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# FeedForward, ReLU and GELU (tanh): the backend's fused ops against the
# forced fallback (FP32 and BF16 activations, training and inference), the
# config (activation, deprecated keys, presets) and the temp arena's FFN
# slices per activation.
add_executable(litnice_gelu_ffn_test tests/gelu_ffn_test.cpp)
target_include_directories(litnice_gelu_ffn_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/observers
    src/profiling
    src/tracking)
target_link_libraries(litnice_gelu_ffn_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin
        litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME gelu_ffn_${plugin}
             COMMAND litnice_gelu_ffn_test
                     ${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cpu.yaml
                     $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# One GPT-2-shaped FFN (768 x 3072), GELU (tanh) and ReLU, forward and
# backward against PyTorch in float64, on every plugin; skipped (exit 77)
# when LITNICELM_TORCH_PYTHON cannot import numpy and torch.
find_program(LITNICELM_TORCH_PYTHON NAMES python3
             DOC "Python with numpy and torch for the gelu_ffn_torch test")
set(GELU_FFN_TORCH_PLUGINS "")
foreach(plugin litnice_backend_cpu litnice_backend_openblas_plugin
        litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    list(APPEND GELU_FFN_TORCH_PLUGINS $<TARGET_FILE:${plugin}>)
  endif()
endforeach()
add_test(NAME gelu_ffn_torch
         COMMAND ${LITNICELM_TORCH_PYTHON} -I
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/gelu_ffn_torch_check.py
                 $<TARGET_FILE:litnice_gelu_ffn_test>
                 ${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cpu.yaml
                 ${CMAKE_CURRENT_BINARY_DIR}/gelu_ffn_torch_tmp
                 ${GELU_FFN_TORCH_PLUGINS})
set_tests_properties(gelu_ffn_torch PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 300)

# Host staging: BF16 tensors reach host readers as exact F32 values.
add_executable(litnice_host_stage_test tests/host_stage_test.cpp)
target_include_directories(litnice_host_stage_test PRIVATE
    include
    src/config
    src/utils
    src/model
)
target_link_libraries(litnice_host_stage_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME host_stage_${plugin}
             COMMAND litnice_host_stage_test $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# Training -> inference end to end on CUDA: both precision presets, rope and
# learned positions, fresh and resumed runs, each model memorizing a fixed
# text and continuing it exactly under greedy inference; across presets, and
# fp32 against the CPU backend. Skipped (exit 77) without the CUDA plugin.
# About 50 s.
if(TARGET litnice_backend_cublas_plugin)
  set(TRAIN_INFER_E2E_CUDA $<TARGET_FILE:litnice_backend_cublas_plugin>)
else()
  set(TRAIN_INFER_E2E_CUDA "")
endif()
add_test(NAME train_infer_e2e
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_infer_e2e.sh
                 $<TARGET_FILE:litnicelm>
                 "${TRAIN_INFER_E2E_CUDA}"
                 $<TARGET_FILE:litnice_backend_cpu>
                 ${CMAKE_CURRENT_BINARY_DIR}/train_infer_e2e_tmp)
set_tests_properties(train_infer_e2e PROPERTIES LABELS e2e SKIP_RETURN_CODE 77
                                                TIMEOUT 300)

# infer_batch: one model load, many prompts (about 10 s).
if(TARGET litnice_backend_cublas_plugin)
  set(INFER_BATCH_E2E_PLUGIN $<TARGET_FILE:litnice_backend_cublas_plugin>)
else()
  set(INFER_BATCH_E2E_PLUGIN $<TARGET_FILE:litnice_backend_cpu>)
endif()
add_test(NAME infer_batch_e2e
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/infer_batch_e2e.sh
                 $<TARGET_FILE:litnicelm>
                 ${INFER_BATCH_E2E_PLUGIN}
                 ${CMAKE_CURRENT_BINARY_DIR}/infer_batch_e2e_tmp)
set_tests_properties(infer_batch_e2e PROPERTIES LABELS e2e TIMEOUT 120)

# Forward-hook plugins (docs/HOOKS.md): the interp plugin through infer_batch,
# checked against the exported weights, the host's call sequence with a fake
# plugin, and the refusals; CPU fp32, CUDA fp32 and bf16_mixed (about 25 s each).
foreach(variant fake fake_bad_abi fake_nosym)
  add_library(litnice_hooks_${variant} SHARED tests/fake_hooks_plugin.cpp)
  target_include_directories(litnice_hooks_${variant} PRIVATE
      include src/litnicelm_utils/include)
endforeach()
target_compile_definitions(litnice_hooks_fake_bad_abi PRIVATE FAKE_ABI=999u)
target_compile_definitions(litnice_hooks_fake_nosym PRIVATE FAKE_NO_SYMBOL)
set(HOOKS_E2E_PLUGINS
    $<TARGET_FILE:litnice_hooks_interp>
    $<TARGET_FILE:litnice_hooks_fake>
    $<TARGET_FILE:litnice_hooks_fake_bad_abi>
    $<TARGET_FILE:litnice_hooks_fake_nosym>)
add_test(NAME hooks_e2e_cpu
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/hooks_e2e.sh
                 $<TARGET_FILE:litnicelm>
                 $<TARGET_FILE:litnice_backend_cpu>
                 ${CMAKE_CURRENT_BINARY_DIR}/hooks_e2e_cpu_tmp fp32
                 ${HOOKS_E2E_PLUGINS})
set_tests_properties(hooks_e2e_cpu PROPERTIES LABELS e2e TIMEOUT 240)
if(TARGET litnice_backend_cublas_plugin)
  foreach(precision fp32 bf16_mixed)
    add_test(NAME hooks_e2e_cuda_${precision}
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/hooks_e2e.sh
                     $<TARGET_FILE:litnicelm>
                     $<TARGET_FILE:litnice_backend_cublas_plugin>
                     ${CMAKE_CURRENT_BINARY_DIR}/hooks_e2e_cuda_${precision}_tmp
                     ${precision}
                     ${HOOKS_E2E_PLUGINS})
    set_tests_properties(hooks_e2e_cuda_${precision} PROPERTIES LABELS e2e
                                                              TIMEOUT 240)
  endforeach()
endif()

# The offline logit lens (tools/interp, docs/LOGIT_LENS.md): Python unit
# tests and an end-to-end run (capture, export, lens) on CPU and CUDA fp32.
# Registered only when the repository's .venv imports numpy and safetensors;
# otherwise one test reports SKIPPED.
set(LOGIT_LENS_PYTHON ${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin/python3)
set(LOGIT_LENS_PY_OK FALSE)
if(EXISTS ${LOGIT_LENS_PYTHON})
  execute_process(COMMAND ${LOGIT_LENS_PYTHON} -c "import numpy, safetensors.numpy"
                  RESULT_VARIABLE LOGIT_LENS_PY_RC OUTPUT_QUIET ERROR_QUIET)
  if(LOGIT_LENS_PY_RC EQUAL 0)
    set(LOGIT_LENS_PY_OK TRUE)
  endif()
endif()
if(LOGIT_LENS_PY_OK)
  add_test(NAME logit_lens_py_unit
           COMMAND ${LOGIT_LENS_PYTHON} -I -m unittest discover -s interp/tests -t .
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/tools)
  set(LOGIT_LENS_BACKENDS cpu)
  if(TARGET litnice_backend_cublas_plugin)
    list(APPEND LOGIT_LENS_BACKENDS cublas_plugin)
  endif()
  foreach(backend ${LOGIT_LENS_BACKENDS})
    add_test(NAME logit_lens_e2e_${backend}
             COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/logit_lens_e2e.sh
                     $<TARGET_FILE:litnicelm>
                     $<TARGET_FILE:litnice_backend_${backend}>
                     $<TARGET_FILE:litnice_hooks_interp>
                     ${LOGIT_LENS_PYTHON}
                     ${CMAKE_CURRENT_SOURCE_DIR}/tools
                     ${CMAKE_CURRENT_BINARY_DIR}/logit_lens_e2e_${backend}_tmp)
    set_tests_properties(logit_lens_e2e_${backend} PROPERTIES LABELS e2e TIMEOUT 240
                                                              SKIP_RETURN_CODE 77)
  endforeach()
else()
  add_test(NAME logit_lens
           COMMAND sh -c "echo 'SKIPPED: .venv lacks numpy and safetensors (tools/interp)'; exit 77")
  set_tests_properties(logit_lens PROPERTIES SKIP_RETURN_CODE 77)
endif()

# The interp plugin's capture specs: layers, positions.
add_executable(litnice_hook_spec_test tests/hook_spec_test.cpp
                                      src/hook_libs/interp/hook_spec.cpp)
target_include_directories(litnice_hook_spec_test PRIVATE src/hook_libs/interp)
add_test(NAME hook_spec COMMAND litnice_hook_spec_test)

# The core gateway for plugins (docs/PLUGINS.md): each op and each refusal,
# on the CPU backend and, when built, the cuBLAS plugin.
add_executable(litnice_core_gateway_test tests/core_gateway_test.cpp)
target_include_directories(litnice_core_gateway_test PRIVATE
    include
    src/config
    src/utils
    src/model
    src/model/memory
    src/plugin_support
)
target_link_libraries(litnice_core_gateway_test PRIVATE litnice_core)
foreach(plugin litnice_backend_cpu litnice_backend_cublas_plugin)
  if(TARGET ${plugin})
    add_test(NAME core_gateway_${plugin}
             COMMAND litnice_core_gateway_test $<TARGET_FILE:${plugin}>)
  endif()
endforeach()

# checkpoint.source: weights from another checkpoint, refusals, and resume
# after init_from (about 20 s).
add_test(NAME init_from_e2e
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/init_from_e2e.sh
                 $<TARGET_FILE:litnicelm>
                 ${INFER_BATCH_E2E_PLUGIN}
                 ${CMAKE_CURRENT_BINARY_DIR}/init_from_e2e_tmp)
set_tests_properties(init_from_e2e PROPERTIES LABELS e2e TIMEOUT 180)

# Train modes: each mode's exit conditions, run ownership, lineage, dry_run
# writing nothing, and the removed flags and keys.
add_test(NAME train_modes_e2e
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/train_modes_e2e.sh
                 $<TARGET_FILE:litnicelm>
                 ${INFER_BATCH_E2E_PLUGIN}
                 ${CMAKE_CURRENT_BINARY_DIR}/train_modes_e2e_tmp)
set_tests_properties(train_modes_e2e PROPERTIES LABELS e2e TIMEOUT 300)

# model.activation in the checkpoint (format v8 for gelu_tanh, refused
# under relu), and ReLU bitwise against the pre-GELU baseline on the public
# configs (CPU training; CUDA forward), where the golden file's platform
# matches this build's; the public corpus is read from
# LITNICELM_REGRESSION_CORPUS_ROOT (default: LITNICELM_WORK_ROOT at
# configure time). About 30 s.
set(LITNICELM_REGRESSION_CORPUS_ROOT "$ENV{LITNICELM_WORK_ROOT}" CACHE PATH
    "Work root holding synthetic/syntetic1.txt for the relu_regression test")
set(RELU_REGRESSION_FINGERPRINT
    "${CMAKE_SYSTEM_PROCESSOR} ${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_BUILD_TYPE} [${CMAKE_CXX_FLAGS}]")
add_test(NAME relu_regression
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/relu_regression.sh
                 $<TARGET_FILE:litnicelm>
                 $<TARGET_FILE:litnice_backend_cpu>
                 "${TRAIN_INFER_E2E_CUDA}"
                 ${CMAKE_CURRENT_SOURCE_DIR}/tests/golden/relu_regression.txt
                 ${CMAKE_CURRENT_BINARY_DIR}/relu_regression_tmp
                 "${RELU_REGRESSION_FINGERPRINT}"
                 "${LITNICELM_REGRESSION_CORPUS_ROOT}")
set_tests_properties(relu_regression PROPERTIES LABELS e2e SKIP_RETURN_CODE 77
                                               TIMEOUT 300)

# Export to a Hugging Face model directory: tiny CPU models (learned and
# rope positions) exported and checked against their checkpoints.
add_executable(litnice_hf_export_test tests/hf_export_test.cpp)
target_include_directories(litnice_hf_export_test PRIVATE
    include
    src/training_session_controller_components
    src/config
    src/utils
    src/model
    src/model/algo
    src/model/memory
    src/tokenizer
)
target_link_libraries(litnice_hf_export_test PRIVATE litnice_core)
add_test(NAME hf_export
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/hf_export_test.sh
                 $<TARGET_FILE:litnicelm>
                 $<TARGET_FILE:litnice_hf_export_test>
                 $<TARGET_FILE:litnice_backend_cpu>
                 ${CMAKE_CURRENT_BINARY_DIR}/hf_export_test_tmp)

# Shared helpers in liblitnicelm_utils (header-only parts).
add_executable(litnicelm_utils_test tests/utils_test.cpp)
target_link_libraries(litnicelm_utils_test PRIVATE litnicelm_utils)
add_test(NAME utils COMMAND litnicelm_utils_test)

# Checker: named checks pass on valid input, report and throw otherwise.
add_executable(litnicelm_checks_test tests/checks_test.cpp)
target_include_directories(litnicelm_checks_test PRIVATE src/model)
target_link_libraries(litnicelm_checks_test PRIVATE litnicelm_utils)
add_test(NAME checks COMMAND litnicelm_checks_test)

# Plugins log through the program's logger: one instance in liblitnicelm_utils.so.
add_library(litnicelm_fake_log_plugin SHARED tests/fake_log_plugin.cpp)
target_link_libraries(litnicelm_fake_log_plugin PRIVATE litnicelm_utils)
add_executable(litnicelm_plugin_log_test tests/plugin_log_test.cpp)
target_link_libraries(litnicelm_plugin_log_test PRIVATE litnicelm_utils dl)
add_test(NAME plugin_log
         COMMAND litnicelm_plugin_log_test $<TARGET_FILE:litnicelm_fake_log_plugin>)

# Experiment-tracking plugin loading, against fake tracking plugins.
foreach(variant fake fake2 fake_bad_abi)
  add_library(litnice_tracking_${variant} SHARED tests/fake_tracking_plugin.cpp)
  target_include_directories(litnice_tracking_${variant} PRIVATE include)
endforeach()
target_compile_definitions(litnice_tracking_fake2 PRIVATE FAKE_NAME="fake2")
target_compile_definitions(litnice_tracking_fake_bad_abi PRIVATE FAKE_ABI=999u)
add_executable(litnice_tracking_sink_test tests/tracking_sink_test.cpp)
target_include_directories(litnice_tracking_sink_test PRIVATE
    include
    src/config
    src/utils
    src/tracking
)
target_link_libraries(litnice_tracking_sink_test PRIVATE litnice_core)
add_test(NAME tracking_sink
         COMMAND litnice_tracking_sink_test
                 $<TARGET_FILE:litnice_tracking_fake>
                 $<TARGET_FILE:litnice_tracking_fake2>
                 $<TARGET_FILE:litnice_tracking_fake_bad_abi>
                 ${CMAKE_CURRENT_BINARY_DIR}/tracking_sink_test_tmp)

# Logging configuration lookup and validation, the log file destination and
# LoggingSetup.
add_executable(litnice_logging_setup_test tests/logging_setup_test.cpp)
target_include_directories(litnice_logging_setup_test PRIVATE include src/logging_setup)
target_link_libraries(litnice_logging_setup_test PRIVATE litnice_core)
add_test(NAME logging_setup
         COMMAND litnice_logging_setup_test
                 ${CMAKE_CURRENT_BINARY_DIR}/logging_setup_test_tmp
                 ${CMAKE_CURRENT_SOURCE_DIR})

# Required LITNICELM_WORK_ROOT and logging configuration, log file on a config
# error, tracking sink defaults under the work root.
add_test(NAME work_root_cli
         COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/work_root_cli_test.sh
                 $<TARGET_FILE:litnicelm>
                 ${CMAKE_CURRENT_SOURCE_DIR}
                 ${CMAKE_CURRENT_BINARY_DIR}/work_root_cli_test_tmp
                 $<TARGET_FILE:litnice_tracking_runs>
                 $<TARGET_FILE:litnice_tracking_tensorboard>)

set(WORKFLOW_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/conf/char_book_abcdef_cuda.yaml" CACHE FILEPATH
    "YAML config used by workflow targets")
set(WORKFLOW_INFER_PROMPT "" CACHE STRING
    "Prompt passed to the infer workflow target")
set(WORKFLOW_TRAIN_MODE "fresh_new" CACHE STRING
    "Train mode of the train workflow target (litnicelm train <mode>), e.g. resume")

add_custom_target(tokenizer_training
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "${CMAKE_COMMAND}" -E echo "$<TARGET_FILE:litnicelm> --tokenizer_trainig --config ${WORKFLOW_CONFIG}"
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "$<TARGET_FILE:litnicelm>" --tokenizer_trainig --config "${WORKFLOW_CONFIG}"
    DEPENDS litnicelm
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
)

add_custom_target(encode
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "${CMAKE_COMMAND}" -E echo "$<TARGET_FILE:litnicelm> --tokenize --config ${WORKFLOW_CONFIG}"
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "$<TARGET_FILE:litnicelm>" --tokenize --config "${WORKFLOW_CONFIG}"
    DEPENDS litnicelm
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
)

add_custom_target(train
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "${CMAKE_COMMAND}" -E echo "$<TARGET_FILE:litnicelm> train ${WORKFLOW_TRAIN_MODE} --config ${WORKFLOW_CONFIG}"
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "$<TARGET_FILE:litnicelm>" train "${WORKFLOW_TRAIN_MODE}" --config "${WORKFLOW_CONFIG}"
    DEPENDS litnicelm
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
)

add_custom_target(dry_run
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "${CMAKE_COMMAND}" -E echo "$<TARGET_FILE:litnicelm> train dry_run --config ${WORKFLOW_CONFIG}"
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "$<TARGET_FILE:litnicelm>" train dry_run --config "${WORKFLOW_CONFIG}"
    DEPENDS litnicelm
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
)

add_custom_target(infer
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "${CMAKE_COMMAND}" -E echo "$<TARGET_FILE:litnicelm> infer --config ${WORKFLOW_CONFIG} ${WORKFLOW_INFER_PROMPT}"
    COMMAND "${CMAKE_COMMAND}" -E echo ""
    COMMAND "$<TARGET_FILE:litnicelm>" infer --config "${WORKFLOW_CONFIG}" "${WORKFLOW_INFER_PROMPT}"
    DEPENDS litnicelm
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    USES_TERMINAL
)

# Every test runs with a work root and a logging configuration of its own
# (both required by the program; docs/FOLDERS.md). Defined last, so it covers
# every add_test above.
get_property(LITNICELM_ALL_TESTS DIRECTORY PROPERTY TESTS)
set_property(TEST ${LITNICELM_ALL_TESTS} PROPERTY ENVIRONMENT
    "LITNICELM_WORK_ROOT=${CMAKE_CURRENT_BINARY_DIR}/work_root_test"
    "LITNICELM_LOG_CONFIG=${CMAKE_CURRENT_SOURCE_DIR}/tests/logging_test.yaml")
