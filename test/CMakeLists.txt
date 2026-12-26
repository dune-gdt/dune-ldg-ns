# Each test is a plain gtest binary with its own main (MPIHelper + TimedLogger).
foreach(binary branched_vessel fstheta_coefficients kovasznay taylor_green vessel vtk_time_series)
  add_executable(test_${binary} ${binary}.cc)
  target_link_libraries(test_${binary} PRIVATE ${DUNE_LIBS} GTest::gtest)
endforeach()

# The convergence studies are sequential and take minutes. Register their parts separately, so that ctest can run them
# in parallel. Running a binary without arguments still runs all of its parts.
add_test(NAME fstheta_coefficients COMMAND test_fstheta_coefficients)
add_test(NAME kovasznay_q1 COMMAND test_kovasznay --gtest_filter=LDG/KovasznayTest.*/0)
add_test(NAME kovasznay_q2 COMMAND test_kovasznay --gtest_filter=LDG/KovasznayTest.*/1)
add_test(NAME branched_vessel COMMAND test_branched_vessel)
add_test(NAME vessel COMMAND test_vessel)
add_test(NAME vtk_time_series COMMAND test_vtk_time_series)
add_test(NAME taylor_green_3d COMMAND test_taylor_green --gtest_filter=TaylorGreen3d.*)
set(_ldg_ns_tests
    branched_vessel
    fstheta_coefficients
    vessel
    vtk_time_series
    kovasznay_q1
    kovasznay_q2
    taylor_green_3d)
foreach(scheme fs-theta crank-nicolson backward-euler)
  add_test(NAME taylor_green_2d_${scheme} COMMAND test_taylor_green --gtest_filter=TaylorGreen2d.*)
  set_property(TEST taylor_green_2d_${scheme} PROPERTY ENVIRONMENT DUNE_LDG_NS_TG_SCHEMES=${scheme})
  list(APPEND _ldg_ns_tests taylor_green_2d_${scheme})
endforeach()
# One BLAS thread per test, ctest does the parallelization. gtest succeeds if a filter matches nothing, ctest must not.
set_property(
  TEST ${_ldg_ns_tests}
  APPEND
  PROPERTY ENVIRONMENT OPENBLAS_NUM_THREADS=1)
set_tests_properties(${_ldg_ns_tests} PROPERTIES LABELS "dune-ldg-ns-test" TIMEOUT 1800 FAIL_REGULAR_EXPRESSION
                                                 "Running 0 tests")

# Extended convergence studies, on demand only (see README.md): not part of the default build, because they take minutes
# to compile. The configuration keeps a plain "ctest" from running them, the label is what the test presets select.
add_executable(test_extended_convergence EXCLUDE_FROM_ALL extended_convergence.cc)
target_link_libraries(test_extended_convergence PRIVATE ${DUNE_LIBS} GTest::gtest)
foreach(study kovasznay_triangles outflow_triangles ethier_steinman_3d taylor_green_fixed_time_step
              taylor_green_coupled_time_step)
  foreach(order 1 2)
    math(EXPR index "${order} - 1")
    set(_name extended_${study}_k${order})
    add_test(
      NAME ${_name}
      COMMAND test_extended_convergence --gtest_filter=LDG/ExtendedConvergence.${study}/${index}
      CONFIGURATIONS Extended)
    set_tests_properties(
      ${_name}
      PROPERTIES LABELS
                 "dune-ldg-ns-extended"
                 TIMEOUT
                 3600
                 FAIL_REGULAR_EXPRESSION
                 "Running 0 tests"
                 ENVIRONMENT
                 OPENBLAS_NUM_THREADS=1)
  endforeach()
endforeach()
