cmake_minimum_required(VERSION 3.25)

FindDynamicLib("Comms")

include_directories("${CMAKE_SHARED_INSTALLS}/bsoncxx/v_noabi")
include_directories("${CMAKE_SHARED_INSTALLS}/mongocxx/v_noabi")


find_package(CURL CONFIG REQUIRED)
if(${Release})
    set(CURL_LIB "${VCPKG_RELEASE_LIB_DIR}/libcurl.lib")
else()
    set(CURL_LIB "${VCPKG_DEBUG_LIB_DIR}/libcurl-d.lib")
endif()

find_package(cpprestsdk CONFIG REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)

find_package(bson CONFIG REQUIRED)
find_package(bsoncxx CONFIG REQUIRED)
find_package(mongocxx CONFIG REQUIRED)


list(APPEND LIST_ONE ${LIST_TWO})

set(LibList
    ${CURL_LIB}

    cpprestsdk::cpprest 
    cpprestsdk::cpprestsdk_zlib_internal 
    cpprestsdk::cpprestsdk_brotli_internal

    nlohmann_json
    nlohmann_json::nlohmann_json

    mongo::bsoncxx_shared
    mongo::mongocxx_shared
)

list(REMOVE_DUPLICATES UsedVcpkgLibs)
set(COMBINED_LIST ${PreStaticLibLst} ${UsedVcpkgLibs} ${LibList})
list(REMOVE_DUPLICATES COMBINED_LIST)
list(REMOVE_ITEM COMBINED_LIST ${LIB})
target_link_libraries(${LIB} PUBLIC
    ${COMBINED_LIST}
)
LINK_LIBRARIES(${CURL_LIB})
list(APPEND UsedVcpkgLibs ${UsedVcpkgLibs})

