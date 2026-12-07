cmake_minimum_required(VERSION 3.22)
project(aliengo_z1_description)

find_package(ament_cmake REQUIRED)

if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/urdf/generated/aliengo_z1_weld_body.urdf)
  message(FATAL_ERROR
    "urdf/generated/aliengo_z1_weld_body.urdf is missing. Generate it with:\n"
    "  python scripts/tools/build_aliengo_z1_ros_description.py")
endif()

install(DIRECTORY urdf DESTINATION share/${PROJECT_NAME})

ament_package()
