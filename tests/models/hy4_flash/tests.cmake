ninfer_add_test(ninfer_hy4_flash_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_vision_kernels_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_kernels.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_vision_kernels_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_vision_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_vision_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_vision_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_engine_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engine_real.cpp"
  LIBRARIES ninfer::engine ninfer::json)
set_tests_properties(ninfer_hy4_flash_engine_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_engram_rows_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_engram_rows.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_hy4_flash_frontend_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_frontend.cpp"
  LIBRARIES ninfer_model_runtime)

ninfer_add_test(ninfer_hy4_flash_prompt_staging_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_staging_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_staging_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_cached_experts_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_cached_experts_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_cached_experts_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_prompt_span_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_prompt_span_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_prompt_span_real_test PROPERTIES SKIP_RETURN_CODE 77)

ninfer_add_test(ninfer_hy4_flash_wide_decode_real_test STANDALONE
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_wide_decode_real.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_hy4_flash_wide_decode_real_test PROPERTIES SKIP_RETURN_CODE 77)

# The DFly2 draft model against its FP64 reference: dfly2_check.py converts a small random release
# with a draft model and runs this driver from the ninfer_tests bundle over it.
ninfer_bundle_program(ninfer_tests ninfer_hy4_flash_dfly2_driver
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/dfly2_driver.cpp"
  LIBRARIES ninfer_model_runtime)
ninfer_test_includes(ninfer_hy4_flash_dfly2_driver)

add_test(NAME ninfer_hy4_flash_dfly2_test
  COMMAND ${Python3_EXECUTABLE} -B "${CMAKE_CURRENT_LIST_DIR}/dfly2_check.py"
    $<TARGET_FILE:ninfer_tests>)
set_tests_properties(ninfer_hy4_flash_dfly2_test PROPERTIES SKIP_RETURN_CODE 77)
