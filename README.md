# turtlebot3-vision-navigation

A TurtleBot3 that changes how it moves depending on the colour of the floor under it, and a
LiDAR safety layer that keeps it off the walls. The camera classifies the floor colour. Each
colour starts its own motion pattern, such as a zigzag, square turns, random headings or
spins. The safety layer preempts any behaviour when something is ahead.

![demo](docs/demo.gif)

*Top-down view of a 3-minute run in the 2D simulator, sped up 12×. The robot turns red while the
safety layer is in control.*

## The arena and the behaviours

The arena is a 6 × 6 m room with nine 2 × 2 m floor tiles in six colours. It is the same layout
as the course's Gazebo world. The behaviour of each colour comes from the course report:

| Colour | Behaviour |
|---|---|
| red | zigzag: short forward legs with alternating 45° turns (the first one half size) |
| green | forward legs with 90° turns in the order left, right, right, left |
| blue | forward leg, then turn to a random heading |
| yellow | alternating arcs |
| orange | like green, with a full 360° spin after every forward leg |
| purple | forward and back, longer forward |

The linear speed ramps up by 5% per control step to 2× and resets when the colour changes.

## How it works

| Module | What it does |
|---|---|
| `vision.py` | HSV thresholds per colour. The largest blob wins, so the tile filling most of the view decides when the robot straddles several. |
| `behaviours.py` | Each behaviour is a generator of primitives: `Drive(v, w, seconds)` and `Turn(angle)`, closed on the odometry yaw. An `Executor` plays them one control tick at a time, so nothing blocks. |
| `safety.py` | Splits the 360° scan into front (±30°), left, back and right sectors. When the front sector is closer than 0.45 m, it turns on the spot towards the more open side until the front is clear beyond 0.7 m. |
| `controller.py` | Arbitration: safety first, then the current colour's behaviour, with the speed ramp. |
| `sim.py` | 2D stand-in for Gazebo: unicycle kinematics, ray-cast LiDAR, and a camera that renders the floor ahead into an image for the same classifier. |
| `ros/colour_nav_ros` | ROS 1 package: camera node, controller node, launch file, and a Gazebo world generated from the same tile layout. |

## Results

There are 20 runs of 10 simulated minutes each, from random start poses. Each ablation removes one
of the two fixes to the safety layer (`make evaluate`).

| Controller | Collisions | Min clearance (m) | Tiles visited (of 9) | Colours seen (of 6) | Time avoiding (%) |
|---|---|---|---|---|---|
| final | 0 | 0.07 ± 0.03 | **7.7 ± 0.8** | **5.5 ± 0.7** | **10 ± 4** |
| no hysteresis | 0 | 0.06 ± 0.02 | 5.9 ± 2.1 | 4.5 ± 1.3 | 26 ± 13 |
| no resync after avoiding | 0 | 0.14 ± 0.07 | 4.2 ± 1.8 | 3.5 ± 1.4 | 34 ± 7 |

None of the variants hit a wall. The difference is in how well each one gets around:

- **Without hysteresis**, the robot stops turning as soon as the front reads 0.45 m. The next
  forward leg brings it straight back, so it spends a quarter of the time avoiding.
- **Without resync**, the rotation made by the safety layer counts towards the behaviour's next
  turn. The turn then undoes the avoidance, and the robot ends up pinned against the same wall.

## Changes from the 2022 version

This started as the CSIAU project at ISEP (2022) with Sara Pereira, in ROS and Gazebo. The
behaviours are the same. The control code was rewritten:

- **Heading.** It was read as `pi * quaternion.w`, which is not an angle and only grows over half
  a turn. It now comes from `atan2` on the full quaternion.
- **Timing.** Turns were timed by publishing `cmd_vel` in loops of 5,000 to 20,500 iterations, so
  their size depended on CPU speed. Turns are now closed on the measured yaw, and everything runs
  in a fixed-rate timer.
- **Colour.** The original took the area of the first contour found, not the largest. Some HSV
  ranges also overlapped: orange with red and yellow, and blue with green.
- **Safety.** Added hysteresis and a fixed turn direction per avoidance, as described in Results.

The ROS nodes are thin wrappers around the same library that the simulator and tests use. The
Gazebo world in this repository is generated from the simulator's tile layout. The rewritten nodes
have not been run in Gazebo yet. The results above come from the 2D simulator.

## Usage

```bash
pip install -e ".[dev]"
make test
make evaluate     # results/evaluation.md, about 1 minute
make demo         # docs/demo.gif
```

With ROS Noetic and the TurtleBot3 packages, put `ros/colour_nav_ros` in a catkin workspace,
`pip install -e .` this repository, then:

```bash
export TURTLEBOT3_MODEL=waffle   # the Waffle has the camera
roslaunch colour_nav_ros colour_arena.launch
```

## License

MIT, see [LICENSE](LICENSE).
