cmake_minimum_required(VERSION 3.0.2)
project(colour_nav_ros)

find_package(catkin REQUIRED)
catkin_package()

catkin_install_python(PROGRAMS nodes/camera_node.py nodes/controller_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
install(DIRECTORY launch worlds DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
