# ADI: the remote matmul client, the split-model client, and a stand-in for the Xbox worker.
# Build with -DGGML_VULKAN=ON to let the split client use this PC's GPU.
cmake_minimum_required(VERSION 3.20)
project(adi CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_RPC ON CACHE BOOL "" FORCE)
set(GGML_RPC_RDMA OFF CACHE BOOL "" FORCE)
# llama-server is the engine of the local service: no web UI, and nothing downloaded.
set(LLAMA_BUILD_COMMON ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER ON CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_USE_PREBUILT_UI OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(ROOT ${CMAKE_CURRENT_SOURCE_DIR}/..)
add_subdirectory(${ROOT}/llama.cpp llama.cpp)
find_package(Threads REQUIRED)

add_executable(adi-matmul client/adi_matmul.cpp)
target_link_libraries(adi-matmul PRIVATE ggml Threads::Threads)

add_executable(adi-split client/adi_split.cpp)
target_link_libraries(adi-split PRIVATE llama ggml Threads::Threads)

add_executable(adi-host-worker host-worker/main.cpp ${ROOT}/src/bridge/adi_worker.cpp
               ${ROOT}/src/bridge/adi_composite.cpp)
target_compile_definitions(adi-host-worker PRIVATE XLLAMA_USE_LLAMA)
target_include_directories(adi-host-worker PRIVATE ${ROOT}/src/bridge ${ROOT}/llama.cpp/ggml/src)
target_link_libraries(adi-host-worker PRIVATE ggml Threads::Threads)
