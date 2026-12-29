# The measured device route profiles ship inside the binary: device_profiles.json (ninfer-calibrate
# --print output of each part, merged) becomes a string in the generated source.
ninfer_text_literals(NINFER_DEVICE_PROFILES_PARTS
  ${CMAKE_CURRENT_SOURCE_DIR}/engine/device_profiles.json)
configure_file(engine/device_profiles_builtin.cpp.in
               ${CMAKE_CURRENT_BINARY_DIR}/engine/device_profiles_builtin.cpp @ONLY)

add_library(ninfer_runtime_support STATIC
  engine/admission_policy.cpp
  engine/context_cache/context_cost.cpp
  engine/context_cache/context_cost_defaults.cpp
  engine/device_profile.cpp
  engine/startup_profile.cpp
  engine/idle_profile.cpp
  engine/device_profile_build_id.cpp
  ${CMAKE_CURRENT_BINARY_DIR}/engine/device_profiles_builtin.cpp
  engine/host_memory.cpp
  engine/kv_capacity.cpp
  engine/prompt_scores.cpp
  engine/public_types.cpp
  prefix_cache/block_hash.cpp
  prefix_cache/prefix_index.cpp
  prefix_cache/tap_planner.cpp
)
ninfer_internal_includes(ninfer_runtime_support)
target_link_libraries(ninfer_runtime_support PUBLIC ninfer_core ninfer_ops ninfer_calibration PRIVATE ninfer::json)
# Calibrated device profiles record the build id (engine/device_profile_build_id.cpp).
ninfer_stamp_build_id(ninfer_runtime_support)

# Public Engine and common contracts; model execution remains in the model layer.
add_library(ninfer_engine STATIC
  engine/action_engine.cpp
  engine/model_instance.cpp
  engine/qwen4_exp_core.cpp
  engine/gemma4_core.cpp
  engine/flint_core.cpp
  engine/sequence_core.cpp
  engine/mistral5_core.cpp
  engine/muse_glimmer_core.cpp
  engine/inkling2_core.cpp
  engine/deepseek_v41_core.cpp
  engine/hy4_flash_core.cpp
  contract/sampling.cpp
  engine/engine.cpp
)
ninfer_internal_includes(ninfer_engine)
target_include_directories(ninfer_engine PUBLIC ${PROJECT_SOURCE_DIR}/include)
target_link_libraries(ninfer_engine PRIVATE
  ninfer_calibration
  ninfer_model_runtime
  ninfer_artifact
  ninfer_core
  ninfer_runtime_support
  ninfer_ops
  ninfer_text
  ninfer_media_decode)
add_library(ninfer::engine ALIAS ninfer_engine)
