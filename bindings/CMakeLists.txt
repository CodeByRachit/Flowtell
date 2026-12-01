pybind11_add_module(_core MODULE module.cpp)
target_link_libraries(_core PRIVATE flowtell::flowtell flowtell::warnings)

# scikit-build-core places this inside the `flowtell` package of the wheel.
install(TARGETS _core LIBRARY DESTINATION flowtell)
