ninfer_add_test(ninfer_dflash2_codebooks_test
  SOURCES "${CMAKE_CURRENT_LIST_DIR}/test_codebooks.cpp"
  LIBRARIES ninfer_model_runtime)
set_tests_properties(ninfer_dflash2_codebooks_test PROPERTIES SKIP_RETURN_CODE 77)
