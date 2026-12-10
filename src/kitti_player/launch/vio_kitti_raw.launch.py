from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import (
    AndSubstitution,
    EqualsSubstitution,
    IfElseSubstitution,
    LaunchConfiguration,
    PathJoinSubstitution,
)
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import Parameter
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    if_foxglove = IfCondition(LaunchConfiguration("foxglove"))
    is_euroc = EqualsSubstitution(LaunchConfiguration("dataset"), "euroc")

    foxglove_bridge = IncludeLaunchDescription(
        AnyLaunchDescriptionSource(
            # Resolved lazily, so foxglove:=false works without the package
            PathJoinSubstitution(
                [
                    FindPackageShare("foxglove_bridge"),
                    "launch",
                    "foxglove_bridge_launch.xml",
                ]
            )
        ),
        launch_arguments={"port": LaunchConfiguration("foxglove_port")}.items(),
        condition=if_foxglove,
    )

    # Runs in the container, where Chromium's own sandbox is not permitted. If
    # Studio is already open, it takes over the link.
    foxglove_studio = ExecuteProcess(
        cmd=[
            "foxglove-studio",
            "--no-sandbox",
            [
                "foxglove://open?ds=foxglove-websocket&ds.url=ws://localhost:",
                LaunchConfiguration("foxglove_port"),
            ],
        ],
        condition=IfCondition(
            AndSubstitution(
                LaunchConfiguration("foxglove"), LaunchConfiguration("studio")
            )
        ),
    )

    player = Node(
        package="kitti_player",
        executable=IfElseSubstitution(
            is_euroc, if_value="euroc_player", else_value="kitti_raw_player"
        ),
        output="screen",
        parameters=[
            Parameter(
                "playback_rate",
                LaunchConfiguration("playback_rate"),
                value_type=float,
            ),
            Parameter(
                "start_delay_s", LaunchConfiguration("start_delay"), value_type=float
            ),
            # MH_02_easy: hand-held until 25 s, on the ground until 38 s.
            Parameter(
                "skip_s",
                IfElseSubstitution(
                    is_euroc,
                    if_value="35.0",
                    else_value="0.0",
                ),
                value_type=float,
            ),
        ],
    )

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "dataset",
                default_value="euroc",
                choices=["kitti", "euroc"],
                description="kitti: KITTI raw drive 0001, euroc: EuRoC MH_02_easy",
            ),
            DeclareLaunchArgument(
                "playback_rate",
                default_value="1.0",
                description="Dataset playback speed (1.0 = real time)",
            ),
            DeclareLaunchArgument(
                "foxglove",
                default_value="true",
                description="Start foxglove_bridge, Foxglove Studio and vio_viewer",
            ),
            DeclareLaunchArgument(
                "studio",
                default_value="true",
                description="Start Foxglove Studio in the container (false: connect from outside)",
            ),
            DeclareLaunchArgument(
                "start_delay",
                default_value=IfElseSubstitution(
                    LaunchConfiguration("foxglove"), if_value="8.0", else_value="0.0"
                ),
                description="Seconds before playback, so that Studio is connected by then",
            ),
            DeclareLaunchArgument(
                "foxglove_port",
                default_value="8765",
                description="foxglove_bridge WebSocket port",
            ),
            player,
            Node(
                package="frontend",
                executable="poseFromVideoFeed_node",
                name="slam_frontend",
                output="screen",
                parameters=[
                    {
                        "image_topic": "/camera/left/image_raw",
                        "camera_info_topic": "/camera/left/camera_info",
                    }
                ],
            ),
            Node(
                package="imu",
                executable="imu_ekf_node",
                name="imu_ekf",
                output="screen",
                parameters=[
                    Parameter(
                        "imu_calib_file",
                        IfElseSubstitution(
                            is_euroc,
                            if_value="/workspace/machine_hall/MH_02_easy/mav0/imu0/sensor.yaml",
                            else_value="",
                        ),
                        value_type=str,
                    )
                ],
            ),
            Node(
                package="kitti_player",
                executable="vio_viewer",
                name="vio_viewer",
                output="screen",
                condition=if_foxglove,
            ),
            foxglove_bridge,
            foxglove_studio,
        ]
    )
