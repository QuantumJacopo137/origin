target_sources(mrcpp-tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_algebra.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_tree.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_symmetry.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_current.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_pauli.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_gauge.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_rotor.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_kramers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_belike.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_hestenes_algebra.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_hestenes_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_hestenes_kramers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_hestenes_dirac.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_biquat_algebra.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_biquat_kernels.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_biquat_kramers.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_biquat_dirac.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_packing_cross.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_covariants.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_start_embedding.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_qq_parity.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/mv_cov_pack.cpp
    )

# mv_start_embedding includes the benchmark start guess (benchmarks/mv/StartGuess.h)
target_include_directories(mrcpp-tests PRIVATE ${PROJECT_SOURCE_DIR}/benchmarks/mv)

add_Catch_test(NAME mv_algebra LABELS "mv_algebra;short")
add_Catch_test(NAME mv_tree LABELS "mv_tree;short")
add_Catch_test(NAME mv_symmetry LABELS "mv_symmetry;short")
add_Catch_test(NAME mv_current LABELS "mv_current;short")
add_Catch_test(NAME mv_pauli LABELS "mv_pauli;short")
add_Catch_test(NAME mv_gauge LABELS "mv_gauge;short")
add_Catch_test(NAME mv_rotor LABELS "mv_rotor;short")
add_Catch_test(NAME mv_kramers LABELS "mv_kramers;short")
add_Catch_test(NAME mv_belike LABELS "mv_belike;short")
add_Catch_test(NAME mv_hestenes_algebra LABELS "mv_hestenes_algebra;short")
add_Catch_test(NAME mv_hestenes_kernels LABELS "mv_hestenes_kernels;short")
add_Catch_test(NAME mv_hestenes_kramers LABELS "mv_hestenes_kramers;short")
add_Catch_test(NAME mv_hestenes_dirac LABELS "mv_hestenes_dirac;short")
add_Catch_test(NAME mv_biquat_algebra LABELS "mv_biquat_algebra;short")
add_Catch_test(NAME mv_biquat_kernels LABELS "mv_biquat_kernels;short")
add_Catch_test(NAME mv_biquat_kramers LABELS "mv_biquat_kramers;short")
add_Catch_test(NAME mv_biquat_dirac LABELS "mv_biquat_dirac;short")
add_Catch_test(NAME mv_packing_cross LABELS "mv_packing_cross;short")
add_Catch_test(NAME mv_covariants LABELS "mv_covariants;short")
# paper revision The last four are extra TEST_CASEs of existing files, selected by their own tags.
add_Catch_test(NAME mv_start_embedding LABELS "mv_start_embedding;short")
add_Catch_test(NAME mv_qq_parity LABELS "mv_qq_parity;short")
add_Catch_test(NAME mv_fierz_tree LABELS "mv_fierz_tree;short")
add_Catch_test(NAME mv_beta_analytic LABELS "mv_beta_analytic;short")
add_Catch_test(NAME mv_kramers_gauge LABELS "mv_kramers_gauge;short")
add_Catch_test(NAME mv_tree_saveload LABELS "mv_tree_saveload;short")
add_Catch_test(NAME mv_cov_pack LABELS "mv_cov_pack;short")
