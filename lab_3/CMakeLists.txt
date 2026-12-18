add_executable(lab3 src/main.cc)
target_link_libraries(lab3 PRIVATE OpenMP::OpenMP_CXX)

foreach(points 400 401 1000 2000 4000)
  add_test(NAME lab_3.b1.n${points} COMMAND lab3 ${points} 4 --check)
  set_tests_properties(lab_3.b1.n${points} PROPERTIES TIMEOUT 30)
endforeach()
