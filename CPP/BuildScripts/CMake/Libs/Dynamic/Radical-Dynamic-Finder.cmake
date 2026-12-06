include("${RADICAL_PATH}/Radical-Static-Libs-Methods.cmake")
include("${RADICAL_PATH}/Radical-Dynamic-Libs-Methods.cmake")

macro(FindDynamicLib FsLIB)
    SET(LIB ${FsLIB})
    # -------------------------- PRE-CONFIG ---------------------------------------
    list(APPEND InstalledIncludeDirs   "${PROJECT_DIR}/${LIB}/include")
    if(${release} AND NOT ${BuildAll})
        return()
    endif()
    # -------------------------- BUILD --------------------------------------------

    UNSET(ProjectFiles)
    FindProgramFiles(ProjectFiles "${PROJECT_DIR}/${LIB}")
    if(NOT TARGET ${LIB})
        add_library(${LIB} SHARED ${ProjectFiles})
    endif()
    add_library(Radical::${LIB} ALIAS ${LIB})
    include_directories(${LIB} PUBLIC ${InstalledIncludeDirs})
    target_link_libraries(${LIB} PRIVATE ${StaticLibs})
    target_link_libraries(${LIB} PRIVATE re2::re2)
    LinkAllSharedLibs(${LIB})

    SetStaticDependenciesOn(${LIB})
    set_target_properties(${LIB} PROPERTIES COMPILE_DEFINITIONS DLL_EXPORT=1)
    # -------------------------- POST-CONFIG --------------------------------------
    SetVisualStudioFilters("Projects.${LIB}" "${ProjectFiles}")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    # -------------------------- END ----------------------------------------------
    list(APPEND SharedLibs "${LIB}")
endmacro()
