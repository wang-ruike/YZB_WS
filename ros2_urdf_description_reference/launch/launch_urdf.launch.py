import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from launch.substitutions import Command, FindExecutable
import xacro

def generate_launch_description():
    urdf_path = os.path.join(get_package_share_directory('lkls73_i1_dual_arm_description'), 'urdf',
                              'lkls73_i1_dual_arm_description.urdf')
    robot_description = Command(
        [FindExecutable(name='xacro'), ' ', urdf_path])
    # with open(urdf_path, 'r') as f:
    #     robot_desc = f.read()

    return LaunchDescription([
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            name='robot_state_publisher',
            parameters=[{'robot_description': robot_description}]
        )
        # Node(
        #     package='joint_state_publisher_gui',
        #     executable='joint_state_publisher_gui',
        #     name='joint_state_publisher_gui'
        # )
        # Node(
        #     package='rviz2',
        #     executable='rviz2',
        #     name='rviz2',
        #     output='screen'
        # )
    ])


