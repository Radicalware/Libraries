cmake_minimum_required(VERSION 3.25)

if(WIN32)
    set(RADICAL_PATH "C:/Source/CMake/Modules")
else()
    set(RADICAL_PATH "/opt/Radicalware/CMake_Modules")
endif()
include("${RADICAL_PATH}/Radical-Lib-Build.cmake")

set(THIS ${ArgProjectName})
project(${THIS})

set(PrivateLibs "")
list(APPEND PrivateLibs "Iterator")
list(APPEND PrivateLibs "Memory")
list(APPEND PrivateLibs "Nexus")
list(APPEND PrivateLibs "xvector")
list(APPEND PrivateLibs "xstring")
list(APPEND PrivateLibs "Macros")
list(APPEND PrivateLibs "xmap")
list(APPEND PrivateLibs "JSON")
list(APPEND PrivateLibs "Stash")

set(PublicLibs "")
list(APPEND PublicLibs "Date")

find_package(CURL CONFIG REQUIRED)
if(${Release})
    set(CURL_LIB "${VCPKG_RELEASE_LIB_DIR}/libcurl.lib")
else()
    set(CURL_LIB "${VCPKG_DEBUG_LIB_DIR}/libcurl-d.lib")
endif()

BuildRadicalProject("MODULE" PrivateLibs PublicLibs)

target_link_libraries(${THIS} PUBLIC
    ${CURL_LIB}
)
