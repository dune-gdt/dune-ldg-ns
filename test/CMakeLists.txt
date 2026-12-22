# Each test is a plain gtest binary with its own main (MPIHelper + TimedLogger).
foreach(binary fstheta_coefficients kovasznay taylor_green)
  add_executable(test_${binary} ${binary}.cc)
  target_link_libraries(test_${binary} PRIVATE ${DUNE_LIBS} GTest::gtest)
endforeach()

# The convergence studies are sequential and take minutes. Register their parts separately, so that ctest can run them
# in parallel. Running a binary without arguments still runs all of its parts.
add_test(NAME fstheta_coefficients COMMAND test_fstheta_coefficients)
add_test(NAME kovasznay_q1 COMMAND test_kovasznay --gtest_filter=LDG/KovasznayTest.*/0)
add_test(NAME kovasznay_q2 COMMAND test_kovasznay --gtest_filter=LDG/KovasznayTest.*/1)
add_test(NAME taylor_green_3d COMMAND test_taylor_green --gtest_filter=TaylorGreen3d.*)
set(_ldg_ns_tests fstheta_coefficients kovasznay_q1 kovasznay_q2 taylor_green_3d)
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
