cmake_minimum_required(VERSION 3.16)
project(g1_description NONE)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY mjcf
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
