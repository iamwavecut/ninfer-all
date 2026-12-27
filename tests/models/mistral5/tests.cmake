ninfer_add_test(ninfer_mistral5_stage_plan_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_stage_plan.cpp"
  LIBRARIES ninfer_model_loading)

ninfer_add_op_test(ninfer_mistral5_verify_head_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_verify_head.cu"
  LIBRARIES ninfer_mistral5_verify_head CUDA::cudart)

ninfer_add_test(ninfer_mistral5_pipeline_graph_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pipeline_graph.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_lookup_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lookup.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_pipeline_cache_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pipeline_cache.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_cpu_expert_cache_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cpu_expert_cache.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_prefix_scheduling_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prefix_scheduling.cpp"
  LIBRARIES ninfer_runtime_support)

ninfer_add_test(ninfer_mistral5_pipeline_kv_share_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pipeline_kv_share.cpp"
  LIBRARIES ninfer_core)

ninfer_add_test(ninfer_mistral5_pipeline_experts_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pipeline_experts.cpp"
  LIBRARIES ninfer_core)

ninfer_add_op_test(ninfer_mistral5_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp" "${CMAKE_CURRENT_LIST_DIR}/test_fp8_rows.cu"
  LIBRARIES ninfer_model_runtime)

ninfer_add_op_test(ninfer_mistral5_gguf_experts_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_gguf_experts.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_mistral5_lora_loader_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_lora_loader.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer::json)

ninfer_add_test(ninfer_mistral5_frontend_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_mistral5_frontend.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_tekken_test NEEDS_SOURCE_DIR
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_tekken.cpp"
  LIBRARIES ninfer_engine ninfer_core ninfer_text ninfer::json)

ninfer_add_test(ninfer_mistral5_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_shared_prompt_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_shared_prompt_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_shared_prompt_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_branches_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_branches_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_branches_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer::engine ninfer::json)
set_tests_properties(ninfer_mistral5_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_mistral5_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_mistral5_pp2_concurrency_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_pp2_concurrency_real.cpp"
  LIBRARIES ninfer::engine ninfer_artifact)
set_tests_properties(ninfer_mistral5_pp2_concurrency_real_test PROPERTIES
  SKIP_RETURN_CODE 77 TIMEOUT 600)
add_test(NAME ninfer_mistral5_pp2_concurrency_host_test
  COMMAND ninfer_mistral5_pp2_concurrency_real_test --self-test)
set_tests_properties(ninfer_mistral5_pp2_concurrency_host_test PROPERTIES TIMEOUT 30)
