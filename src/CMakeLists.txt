foreach(example branched_vessel dfg_cylinder taylor_green vessel)
  add_executable(ldg_ns_${example} ${example}.cc)
  target_link_libraries(ldg_ns_${example} PRIVATE ${DUNE_LIBS})
endforeach()
dune_symlink_to_source_files(FILES branched_vessel.ini dfg_2d_2.ini dfg_2d_3.ini taylor_green.ini vessel.ini)

# A short run on a coarse grid, to keep the example and its VTK output working.
add_test(NAME example_taylor_green COMMAND ldg_ns_taylor_green taylor_green.ini -grid.num_elements 4 -timestepping.dt
                                           0.1 -timestepping.t_end 0.2 -output.vtk_name example_output/taylor_green)
set_tests_properties(example_taylor_green PROPERTIES LABELS "dune-ldg-ns-test" TIMEOUT 300 ENVIRONMENT
                                                     OPENBLAS_NUM_THREADS=1)
