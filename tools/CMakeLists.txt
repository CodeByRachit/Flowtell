# Native command-line tools.
add_executable(flowtell_replay replay.cpp)
set_target_properties(flowtell_replay PROPERTIES OUTPUT_NAME flowtell-replay)
target_link_libraries(flowtell_replay PRIVATE flowtell::flowtell flowtell::warnings)

if(FLOWTELL_BUILD_PYTHON)
  # Shipped inside the wheel as flowtell/bin/flowtell-replay (flowtell.native_replay_path()).
  install(TARGETS flowtell_replay RUNTIME DESTINATION flowtell/bin)
endif()
