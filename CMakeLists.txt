cmake_minimum_required(VERSION 3.24)
project(abi_gpu_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

option(ENABLE_FAST_MATH "Enable CUDA fast math" OFF)

add_executable(matmul_bench
    src/main.cu
    src/matmul.cu
    src/cublas_baseline.cu
)

target_include_directories(matmul_bench PRIVATE include)

target_link_libraries(matmul_bench PRIVATE CUDA::cublas)

target_compile_options(matmul_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Controlled A/B benchmark for the two leading 1024x1024 kernels.
add_executable(matmul_ab_bench
    src/ab_bench.cu
    src/matmul.cu
)

target_include_directories(matmul_ab_bench PRIVATE include)

target_compile_options(matmul_ab_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_ab_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_ab_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Milestone 17: controlled comparison of M13 against exact-1024 fast paths.
add_executable(matmul_m17_bench
    src/m17_bench.cu
    src/matmul.cu
)

target_include_directories(matmul_m17_bench PRIVATE include)

target_compile_options(matmul_m17_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m17_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m17_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Milestone 18: first Tensor Core / WMMA implementation.
add_executable(matmul_m18_bench
    src/m18_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
)

target_include_directories(matmul_m18_bench PRIVATE include)

target_compile_options(matmul_m18_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m18_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m18_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)



# Milestone 19: shared-memory-staged Tensor Core / WMMA implementation.
add_executable(matmul_m19_bench
    src/m19_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
)

target_include_directories(matmul_m19_bench PRIVATE include)

target_compile_options(matmul_m19_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m19_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m19_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Milestone 20: custom Tensor Core WMMA vs cuBLAS Tensor Core reference.
add_executable(matmul_m20_bench
    src/m20_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
    src/cublas_tensor.cu
)

target_include_directories(matmul_m20_bench PRIVATE include)
target_link_libraries(matmul_m20_bench PRIVATE CUDA::cublas)

target_compile_options(matmul_m20_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m20_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m20_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Milestone 21: final Tensor Core tuning pass.
add_executable(matmul_m21_bench
    src/m21_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
    src/cublas_tensor.cu
)

target_include_directories(matmul_m21_bench PRIVATE include)

target_link_libraries(matmul_m21_bench PRIVATE CUDA::cublas)

target_compile_options(matmul_m21_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m21_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m21_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Milestone 22: final Tensor Core tuning and winner selection.
add_executable(matmul_m22_bench
    src/m22_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
    src/cublas_tensor.cu
)

target_include_directories(matmul_m22_bench PRIVATE include)

target_link_libraries(matmul_m22_bench PRIVATE CUDA::cublas)

target_compile_options(matmul_m22_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

if(ENABLE_FAST_MATH)
    target_compile_options(matmul_m22_bench PRIVATE
        "$<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>"
    )
endif()

set_target_properties(matmul_m22_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Final portfolio benchmark: promoted custom kernel vs cuBLAS Tensor Core.
add_executable(matmul_final_bench
    src/final_bench.cu
    src/matmul.cu
    src/wmma_matmul.cu
    src/cublas_tensor.cu
)

target_include_directories(matmul_final_bench PRIVATE include)

target_link_libraries(matmul_final_bench PRIVATE CUDA::cublas)

target_compile_options(matmul_final_bench PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-O3;-Wall;-Wextra;-Wpedantic>"
    "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-lineinfo>"
)

set_target_properties(matmul_final_bench PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)
