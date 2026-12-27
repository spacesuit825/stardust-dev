add_library(stardust STATIC
    "${CMAKE_CURRENT_SOURCE_DIR}/engine/core/application.cpp"
)

target_include_directories(stardust PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/engine")

target_link_libraries(stardust PUBLIC CUDA::cudart CUDA::cuda_driver)

if(STARDUST_DOUBLE_PRECISION)
    target_compile_definitions(stardust PUBLIC STARDUST_PRECISION_DOUBLE)
else()
    target_compile_definitions(stardust PUBLIC STARDUST_PRECISION_HYBRID)
endif()

add_executable(stardust "${CMAKE_CURRENT_SOURCE_DIR}/main.cpp")
target_link_libraries(stardust PRIVATE stardust)
