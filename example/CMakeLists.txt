cmake_minimum_required(VERSION 3.16)
project(seg_mat_npu LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)

# 指向 BatchedSmallMatMul 算子的构建目录
set(OP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../BatchedSmallMatMul")
set(OP_BUILD "${OP_DIR}/build")

set(ACL_INCLUDE "$ENV{ASCEND_HOME_PATH}/aarch64-linux/include")
set(ACL_LIB     "$ENV{ASCEND_HOME_PATH}/lib64")

add_executable(seg_mat_npu seg_mat_npu.cpp)

target_include_directories(seg_mat_npu PRIVATE
    ${ACL_INCLUDE}
    ${OP_DIR}/op_host    # npu_matmul_api.h
)

# 链接 NPU API 库 + ACL 运行时
target_link_libraries(seg_mat_npu PRIVATE
    ${OP_BUILD}/libnpu_matmul_api.so
    ${ACL_LIB}/libascendcl.so
    dl pthread
)

target_link_directories(seg_mat_npu PRIVATE ${OP_BUILD} ${ACL_LIB})
target_compile_options(seg_mat_npu PRIVATE -O2 -Wall)
