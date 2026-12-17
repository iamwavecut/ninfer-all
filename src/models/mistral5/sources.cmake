target_sources(ninfer_model_loading PRIVATE "${CMAKE_CURRENT_LIST_DIR}/model.cpp")
target_sources(ninfer_model_runtime PRIVATE
  "${CMAKE_CURRENT_LIST_DIR}/executor.cpp"
  "${CMAKE_CURRENT_LIST_DIR}/kernels.cu"
  "${CMAKE_CURRENT_LIST_DIR}/experts.cu"
  "${CMAKE_CURRENT_LIST_DIR}/recurrence.cu"
  "${CMAKE_CURRENT_LIST_DIR}/attention.cu")
target_link_libraries(ninfer_model_runtime PRIVATE ${NINFER_CUBLAS_TARGET})
