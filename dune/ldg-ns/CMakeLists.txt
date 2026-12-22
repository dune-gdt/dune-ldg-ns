file(
  GLOB_RECURSE _ldg_ns_headers
  RELATIVE ${CMAKE_CURRENT_SOURCE_DIR}
  "*.hh")
foreach(header IN LISTS _ldg_ns_headers)
  get_filename_component(_dir ${header} DIRECTORY)
  install(FILES ${header} DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/dune/ldg-ns/${_dir})
endforeach()
