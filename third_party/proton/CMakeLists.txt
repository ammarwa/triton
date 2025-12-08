project(Proton LANGUAGES CXX)

set(PROTON_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/csrc")
set(PROTON_COMMON_DIR "${CMAKE_CURRENT_SOURCE_DIR}/common")

# ============ Check for includes =============
if(NOT CUPTI_INCLUDE_DIR)
  message(FATAL_ERROR "CUPTI include directory not defined")
endif()
if(NOT ROCTRACER_INCLUDE_DIR)
  message(FATAL_ERROR "ROCTRACER include directory not defined")
endif()
# ROCprofiler-SDK is optional (ROCm 7.0+)
if(NOT ROCPROFILER_INCLUDE_DIR)
  if(EXISTS "/opt/rocm/include/rocprofiler-sdk")
    set(ROCPROFILER_INCLUDE_DIR "/opt/rocm/include")
  elseif(EXISTS "/opt/rocm-7.0.0/include/rocprofiler-sdk")
    set(ROCPROFILER_INCLUDE_DIR "/opt/rocm-7.0.0/include")
  else()
    message(STATUS "ROCprofiler-SDK not found - will use roctracer only")
  endif()
endif()
if(NOT JSON_INCLUDE_DIR)
  message(FATAL_ERROR "JSON include directory not defined")
endif()

# ============ Dependencies =============
find_package(Python3 REQUIRED Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED HINTS "${Python3_SITELIB}")

# ============ Define a GLOBAL property to store object-libraries ============
set_property(GLOBAL PROPERTY PROTON_LIBS "")

# ============ Define a function to create object libraries ============
function(add_proton_library name)
  add_library(${name} OBJECT ${ARGN})

  target_link_libraries(${name} PRIVATE Python3::Module pybind11::headers)

  # Use system to skip warnings caused by legacy clang compilers
  target_include_directories(${name}
    SYSTEM PRIVATE
      "${ROCTRACER_INCLUDE_DIR}"
  )

  target_include_directories(${name}
    PRIVATE
      "${CUPTI_INCLUDE_DIR}"
      "${JSON_INCLUDE_DIR}"
      "${PROTON_COMMON_DIR}/include"
      "${PROTON_SRC_DIR}/include"
  )

  # Add ROCprofiler-SDK include directory if available
  if(ROCPROFILER_INCLUDE_DIR)
    target_include_directories(${name}
      SYSTEM PRIVATE
        "${ROCPROFILER_INCLUDE_DIR}"
    )
  endif()

  # If HIP is AMD-based
  target_compile_definitions(${name} PRIVATE __HIP_PLATFORM_AMD__)

  # Append this library name to the GLOBAL property "PROTON_LIBS"
  set_property(GLOBAL APPEND PROPERTY PROTON_LIBS ${name})
endfunction()

# ============ Add subdirectory with actual code that calls add_proton_library ============
add_subdirectory("${PROTON_COMMON_DIR}")
add_subdirectory("${PROTON_SRC_DIR}")

# ============ Add subdirectory with proton tests ============
add_subdirectory(test)

# ============ Possibly handle macOS specifics ============
if(APPLE)
  set(CMAKE_SHARED_LIBRARY_SUFFIX ".so")
  # Other platforms build with -flto, but we found that this adds significant overhead to our macos CI without providing a major benefit.
  set(PROTON_PYTHON_LDFLAGS "-undefined dynamic_lookup")
endif()

# ============ Collect all object libraries from property and build final shared lib ============
get_property(_proton_obj_libs GLOBAL PROPERTY PROTON_LIBS)

if(NOT _proton_obj_libs)
  message(WARNING "No object libraries were defined in 'PROTON_LIBS'!")
endif()

set(_proton_obj_sources "")
foreach(_lib IN LISTS _proton_obj_libs)
  list(APPEND _proton_obj_sources $<TARGET_OBJECTS:${_lib}>)
  message(STATUS "Collecting object files from ${_lib}")
endforeach()

add_library(proton SHARED ${_proton_obj_sources})

target_link_libraries(proton PRIVATE Python3::Module)

# Link rocprofiler-sdk library if available
if(ROCPROFILER_INCLUDE_DIR)
  find_library(ROCPROFILER_SDK_LIB
    NAMES rocprofiler-sdk
    PATHS /opt/rocm/lib /opt/rocm-7.0.0/lib
    NO_DEFAULT_PATH)
  if(ROCPROFILER_SDK_LIB)
    target_link_libraries(proton PRIVATE ${ROCPROFILER_SDK_LIB})
    message(STATUS "Linking rocprofiler-sdk: ${ROCPROFILER_SDK_LIB}")
  else()
    message(STATUS "rocprofiler-sdk library not found - external correlation may not work")
  endif()
endif()

# Apply any macOS linker flags or extra link options
if(PROTON_PYTHON_LDFLAGS)
  target_link_options(proton PRIVATE ${PROTON_PYTHON_LDFLAGS})
endif()
