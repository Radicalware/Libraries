include("${RADICAL_PATH}/Radical-Lib-Config.cmake")
include("${RADICAL_PATH}/Radical-Static-Libs-Methods.cmake")
include("${RADICAL_PATH}/Radical-Dynamic-Libs-Methods.cmake")

macro(BuildRadicalProject InLibType InPrivateLibs InPublicLibs)
    # -------------------------- CONFIG -----------------------------------------------------
    # InLibType = {MODLULE : DLL},{STATIC : LIB}    
    add_compile_definitions("BuildingLib")
    SetLocalInstallDirs()

    find_package(re2)

    FindProgramFiles(ProjectFiles "${BUILD_DIR}")

    if(UsingCUDA)
        SetCudaConfig()
    endif()
    
    add_library(${THIS} ${InLibType} ${ProjectFiles})
    add_library(Radical::${THIS} ALIAS ${THIS})

    foreach(Lib IN LISTS ${InPrivateLibs})
        find_package("${Lib}")
    endforeach()

    foreach(Lib IN LISTS ${InPublicLibs})
        find_package("${Lib}")
    endforeach()

    target_include_directories(${THIS} PRIVATE
        ${InstalledIncludeDirs}
    )

    if(${debug} OR ${BuildAll})
        foreach(Lib IN LISTS ${InPrivateLibs})
            target_link_libraries(${THIS} PRIVATE "Radical::${Lib}")
        endforeach()
    endif()

    SetAllDependenciesOn(${THIS})

    # message("Linking re2: ${RE2_LIB_PATH}")
    # target_link_libraries(${THIS} PRIVATE re2::re2)
    LinkStatic(${THIS} re2)
    LinkAllSharedLibs(${THIS})

    # -------------------------- INSTALL ----------------------------------------------------

    include("${RADICAL_PATH}/Radical-Lib-Install.cmake")
    SetVisualStudioFilters("Project" "${ProjectFiles}")
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

    # -------------------------- END --------------------------------------------------------
endmacro()
