# ROS 2 packages for the deploy side

`g1_perception`: G1 head MID-360 -> DLIO odometry -> elevation_mapping_cupy -> rviz.
Input is `/livox/lidar` + `/livox/imu` (livox_ros_driver2 format), from the real driver or
from unitree_mujoco `-l 1`.

## Workspace (`~/unitree/ros2_ws`)

```bash
sudo apt install -y ros-humble-pcl-ros ros-humble-grid-map-rviz-plugin \
    ros-humble-rviz2 ros-humble-rviz-default-plugins ros-humble-rosidl-generator-dds-idl
git clone https://github.com/unitreerobotics/unitree_ros.git ~/unitree/unitree_ros    # G1 URDF + meshes
git clone https://github.com/unitreerobotics/unitree_ros2.git ~/unitree/unitree_ros2  # unitree_hg msgs

mkdir -p ~/unitree/ros2_ws/src && cd ~/unitree/ros2_ws/src
ln -s ~/isaacsim/unitree_rl_lab/deploy/ros2/g1_perception g1_perception
ln -s ~/unitree/unitree_ros2/cyclonedds_ws/src/unitree/unitree_hg unitree_hg
git clone -b feature/ros2 https://github.com/vectr-ucla/direct_lidar_inertial_odometry.git
git clone https://github.com/leggedrobotics/elevation_mapping_cupy.git && git -C elevation_mapping_cupy checkout d9e1c9f  # ros2 branch
git clone https://github.com/Box-Robotics/ros2_numpy.git
cd .. && colcon build --symlink-install --packages-up-to g1_perception elevation_mapping_cupy \
    --cmake-args -DCMAKE_BUILD_TYPE=Release

# cupy + chainer for elevation_mapping_cupy, in <ws>/.venv (the launch file uses it when
# present). ROS python packages come from the system (--system-site-packages). chainer is
# the traversability filter backend (use_chainer: true), so no torch; it only ships as an
# sdist that needs setuptools < 70.
uv venv --python /usr/bin/python3 --system-site-packages .venv
uv pip install --python .venv/bin/python cupy-cuda12x==13.6.0 "numpy<2" scipy simple-parsing \
    transforms3d ruamel.yaml shapely matplotlib "setuptools<70" wheel
uv pip install --python .venv/bin/python --no-build-isolation chainer
# without a system CUDA toolkit (this PC): CUDA libraries from pip (~1 GB)
uv pip install --python .venv/bin/python nvidia-cuda-nvrtc-cu12 nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

On the Jetson, skip the nvidia-* wheels (JetPack has CUDA); cupy-cuda12x has aarch64
wheels. Or leave the map for later with `map:=false`.

## Run (MuJoCo)

```bash
g1sim -s testbench_v3_room.xml -l 1   # 1. sim with the MID-360
g1lidar                               # 2. perception + rviz, while the robot hangs still
                                      #    (DLIO calibrates the IMU for the first 3 s)
g1m                                   # 3. walk: 1 -> Enter -> 9
```

`g1lidar` (in `~/.bashrc`) sources ROS 2 + the workspace, sets CycloneDDS on `lo`
(`-n eth0` for the robot's network) with `ROS_DOMAIN_ID=0`, and runs
`ros2 launch g1_perception perception.launch.py` with the rest of its args
(`map:=false`, `rviz:=false`, `dlio_map:=true`, `urdf:=...`):

```bash
g1lidar() ( n=lo; if [ "$1" = -n ]; then n=$2; shift 2; fi
            source /opt/ros/humble/setup.bash; source ~/unitree/ros2_ws/install/setup.bash
            export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$n\"/></Interfaces></General></Domain></CycloneDDS>"
            exec ros2 launch g1_perception perception.launch.py "$@" )
```

Notes:
- Map heights are in `odom`, whose origin is the torso at start (the floor reads about -1.2 m).
  Restart step 2 after resetting the sim.
- DLIO publishes the torso as `dlio_torso`; `g1_state` hangs `pelvis` under it, so the URDF
  model (driven by `/lowstate`) stands where DLIO says.
- On `lo` CycloneDDS has no multicast and allows about 10 participants (processes) per
  domain, sim and g1_ctrl included. Too many and g1_ctrl dies with "Failed to find a free
  participant index"; check for leftover nodes from an earlier run.

## Jetson (JetPack 6, real robot)

Ubuntu 22.04, so ROS 2 Humble installs directly (no Docker). The Jetson reaches the G1 over the wired
`eno1` (`192.168.123.200/24`, LiDAR at `192.168.123.120`). A few steps differ from the PC above.

```bash
# 1. ROS 2 Humble (add the ros2 apt repo first: https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)
sudo apt install -y ros-humble-ros-base ros-humble-rmw-cyclonedds-cpp ros-humble-pcl-ros \
    ros-humble-robot-state-publisher ros-humble-rosidl-generator-dds-idl ros-humble-grid-map-msgs \
    ros-humble-tf-transformations ros-humble-cv-bridge python3-colcon-common-extensions \
    ros-humble-foxglove-bridge ros-humble-grid-map-visualization      # no rviz2 here

# 2. Livox (MID-360): SDK to /usr/local, driver in the workspace
mkdir -p ~/unitree && cd ~/unitree
git clone https://github.com/Livox-SDK/Livox-SDK2.git
(cd Livox-SDK2 && mkdir build && cd build && cmake .. && make -j && sudo make install && sudo ldconfig)
git clone https://github.com/Livox-SDK/livox_ros_driver2.git
cd livox_ros_driver2
cp package_ROS2.xml package.xml && cp -r launch_ROS2 launch        # what build.sh does, minus its rm -rf of the workspace
sed -i 's/192\.168\.1\.5"/192.168.123.200"/; s/"ip" : "192\.168\.1\.12"/"ip" : "192.168.123.120"/' config/MID360_config.json
sed -i 's/^xfer_format   = 1 /xfer_format   = 0 /' launch_ROS2/msg_MID360_launch.py    # PointCloud2, as the sim
ln -s ~/unitree/livox_ros_driver2 ~/unitree/ros2_ws/src/livox_ros_driver2             # after step 3's mkdir

# 3. Workspace: the Workspace section above, minus the rviz apt packages. Build with the system
#    CycloneDDS only (the Jetson's ~/.bashrc may point CYCLONEDDS_HOME at another one):
env -u CYCLONEDDS_HOME bash -c 'source /opt/ros/humble/setup.bash && cd ~/unitree/ros2_ws &&
  colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Release'
#    .venv: same uv commands, cupy-cuda12x, and no nvidia-* wheels (JetPack has CUDA).
```

`g1lidar`: the function above with `n=eno1` as the default (and `rviz:=false`).

No screen on the Jetson: view it from a Mac with Foxglove. `g1fox` runs `foxglove_bridge` (localhost only)
and `grid_map_visualization`, which turns the height map (GridMap, not drawable in Foxglove) into the
PointCloud2 `/elevation_points`:

```bash
g1fox() ( n=eno1; if [ "$1" = -n ]; then n=$2; shift 2; fi
          source /opt/ros/humble/setup.bash; source ~/unitree/ros2_ws/install/setup.bash
          export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 CYCLONEDDS_URI="<CycloneDDS><Domain><General><Interfaces><NetworkInterface name=\"$n\"/></Interfaces></General></Domain></CycloneDDS>"
          ros2 run grid_map_visualization grid_map_visualization --ros-args --params-file ~/unitree/g1_foxglove/gridmap_viz.yaml >/dev/null 2>&1 &
          trap 'kill $! 2>/dev/null' EXIT
          ros2 launch foxglove_bridge foxglove_bridge_launch.xml address:=127.0.0.1 "$@" )
```

```yaml
# ~/unitree/g1_foxglove/gridmap_viz.yaml
grid_map_visualization:
  ros__parameters:
    grid_map_topic: /elevation_mapping_node/elevation_map_raw
    grid_map_visualizations: [elevation_points]
    elevation_points:
      type: point_cloud
      params: {layer: elevation}
```

Run (three Jetson terminals, then the tunnel on the Mac):

```bash
sudo jetson_clocks      # before running a policy: pins clocks at the power mode's max; without it the policy step
                        # ran up to 24 ms late (2026-12-01). Still late: MAXN (sudo nvpmodel -q, then -m 0; kept
                        # across reboots). Undo: --store once after boot, --restore when done (or reboot).
ros2 launch livox_ros_driver2 msg_MID360_launch.py   # source ROS 2 + the workspace first
g1lidar map:=true                                    # robot still for the first 3 s (map:=false for DLIO only)
g1fox
# Mac:  ssh -N -L 8765:localhost:8765 jetson@<jetson>   ->  Foxglove: ws://localhost:8765
```

In the 3D panel set the frame to `odom` and add `/elevation_points`, `/livox/lidar`, TF.
Check first: `ros2 topic hz /livox/lidar` (10 Hz) and `/livox/imu` (200 Hz).

### Measured on the real G1 (head MID-360, 2026-12-01)

- Rates: `/livox/lidar` 10 Hz (~20,000 points per frame, about a third of them no-return `(0, 0, 0)`), `/livox/imu` 200 Hz,
  DLIO odom ~98 Hz, `elevation_map_raw` 10 Hz.
- The floor within ~1 m of the robot is not seen: the sensor's blind cone (~38 deg around straight down) hides it
  (sensor ~1.25 m high; 0 % valid cells within 0.6 m while standing still). **Walk to accumulate the map**: cells seen
  ahead stay in the map and fill the area under the feet (0-0.3 m: ~90 % valid after walking).
- Even then about 80 % of the 4 x 4 m map is valid (~79 % overall, ~75 % at 1.5-2 m). Holes need filling (e.g. the
  `inpaint` layer) before the map is used as a policy input. Heights were not checked against the floor yet.
- The map is not forgotten over time (time only adds variance). Cells are dropped when they leave the 4 m window around
  the robot; visibility cleanup only touches cells currently in view.
- DLIO died once during a walking trial (`free(): invalid next size`, exit -6); a second 90 s run did not reproduce it.

### Map height check (to do)

G1-Fpm's patches read 5-8 cm lower after walking than the sole fill before it (real runs, 2026-12-01), which may be a
map bias or just the pelvis crouching lower. To tell: on flat floor in Velocity, stand 10 s, walk 2 m forward and back
slowly, stand 10 s, while recording

```bash
ros2 bag record -o flat_check /elevation_mapping_node/elevation_map_raw /tf /tf_static /fpm/map /fpm/pose
```

Then compare cupy's floor with the sole (ankle TF - 3.5 cm) by distance from the robot: a constant gap is a z error
(TF / DLIO), one growing with distance a mount pitch error, a change after walking DLIO drift, and scatter cupy itself.
