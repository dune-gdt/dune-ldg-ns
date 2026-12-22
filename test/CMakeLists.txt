# Each test is a plain gtest binary with its own main (MPIHelper + TimedLogger).
set(_ldg_ns_tests fstheta_coefficients kovasznay taylor_green)
foreach(test_name IN LISTS _ldg_ns_tests)
  add_executable(test_${test_name} ${test_name}.cc)
  target_link_libraries(test_${test_name} PRIVATE ${DUNE_LIBS} GTest::gtest)
  add_test(NAME ${test_name} COMMAND test_${test_name})
  set_tests_properties(${test_name} PROPERTIES LABELS "dune-ldg-ns-test")
endforeach()
# the temporal convergence study takes a few minutes in Release builds
set_tests_properties(taylor_green kovasznay PROPERTIES TIMEOUT 1800)
