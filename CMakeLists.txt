cmake_minimum_required(VERSION 3.18)
project(node_torch LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_PREFIX_PATH)
  if(DEFINED ENV{LIBTORCH_PATH} AND EXISTS "$ENV{LIBTORCH_PATH}")
    list(APPEND CMAKE_PREFIX_PATH "$ENV{LIBTORCH_PATH}")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.libtorch/libtorch")
    list(APPEND CMAKE_PREFIX_PATH "${CMAKE_CURRENT_SOURCE_DIR}/.libtorch/libtorch")
  endif()
endif()

find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

# Locate node-addon-api include directory
execute_process(
  COMMAND node -p "require('node-addon-api').include_dir"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  OUTPUT_VARIABLE NODE_ADDON_API_DIR
  OUTPUT_STRIP_TRAILING_WHITESPACE
)

file(GLOB NATIVE_SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/native/src/*.cpp")

add_library(${PROJECT_NAME} SHARED ${NATIVE_SOURCES} ${CMAKE_JS_SRC})

if(NOT CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/build/Release")
endif()

if(APPLE)
  set(_BUILD_RPATH "@loader_path;@loader_path/lib;${TORCH_INSTALL_PREFIX}/lib")
  set(_INSTALL_RPATH "@loader_path;@loader_path/lib")
else()
  set(_BUILD_RPATH "\$ORIGIN;\$ORIGIN/lib;${TORCH_INSTALL_PREFIX}/lib")
  set(_INSTALL_RPATH "\$ORIGIN;\$ORIGIN/lib")
endif()

set_target_properties(${PROJECT_NAME} PROPERTIES
  PREFIX ""
  SUFFIX ".node"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_LIBRARY_OUTPUT_DIRECTORY}"
  BUILD_RPATH "${_BUILD_RPATH}"
  INSTALL_RPATH "${_INSTALL_RPATH}"
)

install(TARGETS ${PROJECT_NAME}
  LIBRARY DESTINATION .
  RUNTIME DESTINATION .
)

target_include_directories(${PROJECT_NAME} PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/native/src"
  "${NODE_ADDON_API_DIR}"
  "${CMAKE_JS_INC}"
)

target_compile_definitions(${PROJECT_NAME} PRIVATE
  NAPI_VERSION=8
  NAPI_CPP_EXCEPTIONS
  BUILDING_NODE_EXTENSION
)

if(MSVC)
  target_compile_options(${PROJECT_NAME} PRIVATE /EHsc)
else()
  target_compile_options(${PROJECT_NAME} PRIVATE -fexceptions -O2 -Wall -Wextra -Wno-unused-parameter)
endif()

target_link_libraries(${PROJECT_NAME} PRIVATE
  "${TORCH_LIBRARIES}"
)
if(CMAKE_JS_LIB)
  target_link_libraries(${PROJECT_NAME} PRIVATE "${CMAKE_JS_LIB}")
endif()
