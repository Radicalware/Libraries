include("${RADICAL_PATH}/Radical-Static-Libs-Methods.cmake")
include("${RADICAL_PATH}/Radical-Dynamic-Libs-Methods.cmake")

macro(FindStaticLib FsLIB)
    SET(LIB ${FsLIB})
    # -------------------------- PRE-CONFIG ---------------------------------------
    list(APPEND InstalledIncludeDirs   "${PROJECT_DIR}/${LIB}/include")
    list(APPEND StaticLibs ${LIB})
    if(${release} AND NOT ${BuildAll})
        LinkStatic(${THIS} ${LIB})
        return()
    endif()
    # -------------------------- BUILD --------------------------------------------

    UNSET(ProjectFiles)
    FindProgramFiles(ProjectFiles "${PROJECT_DIR}/${LIB}")

    if(NOT TARGET ${LIB})
        add_library(${LIB} STATIC ${ProjectFiles})
    endif()
    #ConfigCUDA(${LIB})
    add_library(Radical::${LIB} ALIAS ${LIB})
    include_directories(${InstalledIncludeDirs})
    target_link_libraries(${LIB} PRIVATE re2::re2)
    LinkAllSharedLibs(${LIB})

    #target_link_libraries(${LIB} ${PreStaticLibLst})
    SetStaticDependenciesOn(${LIB})
    list(APPEND PreStaticLibLst "${LIB}")
    # -------------------------- POST-CONFIG --------------------------------------
    SetVisualStudioFilters("Projects.${LIB}" "${ProjectFiles}")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
    # -------------------------- END ----------------------------------------------
endmacro()
