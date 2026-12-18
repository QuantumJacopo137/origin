get_filename_component(_dirname ${CMAKE_CURRENT_LIST_DIR} NAME)

# header-only for now (Phase 1 algebra layer)
list(APPEND ${_dirname}_h
  ${CMAKE_CURRENT_SOURCE_DIR}/algebra.h
  ${CMAKE_CURRENT_SOURCE_DIR}/Multivector.h
  ${CMAKE_CURRENT_SOURCE_DIR}/mv_kernels.h
  ${CMAKE_CURRENT_SOURCE_DIR}/hestenes.h
  ${CMAKE_CURRENT_SOURCE_DIR}/biquat.h
  ${CMAKE_CURRENT_SOURCE_DIR}/ChannelCalculators.h
  ${CMAKE_CURRENT_SOURCE_DIR}/DensityCalculators.h
  ${CMAKE_CURRENT_SOURCE_DIR}/Covariants.h
  ${CMAKE_CURRENT_SOURCE_DIR}/KramersLinAlg.h
  ${CMAKE_CURRENT_SOURCE_DIR}/DiracCalculator.h
  ${CMAKE_CURRENT_SOURCE_DIR}/QuatPairKernels.h
  ${CMAKE_CURRENT_SOURCE_DIR}/KramersGauge.h
  )

file(MAKE_DIRECTORY ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}/${_dirname})
foreach(_header IN LISTS ${_dirname}_h)
  configure_file(
    ${_header}
    ${PROJECT_BINARY_DIR}/${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}/${_dirname}
    COPYONLY
    )
  install(
    FILES ${_header}
    DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/${PROJECT_NAME}/mv
    )
endforeach()
