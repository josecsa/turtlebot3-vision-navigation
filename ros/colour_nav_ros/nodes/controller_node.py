#!/usr/bin/env python3
"""Run the colour behaviours and the LiDAR safety layer at a fixed rate and publish cmd_vel."""

import numpy as np
import rospy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Int8

from colour_nav.behaviours import yaw_from_quaternion
from colour_nav.controller import Controller
from colour_nav.vision import Colour


class Node:
    def __init__(self) -> None:
        rate = rospy.get_param("~rate", 5.0)
        self.ctrl = Controller(rate_hz=rate, seed=rospy.get_param("~seed", 0))
        self.colour = None
        self.ranges = None
        self.yaw = 0.0
        self.pub = rospy.Publisher("cmd_vel", Twist, queue_size=1)
        rospy.Subscriber("/colour_nav/colour", Int8, self.on_colour, queue_size=1)
        rospy.Subscriber("scan", LaserScan, self.on_scan, queue_size=1)
        rospy.Subscriber("odom", Odometry, self.on_odom, queue_size=1)
        rospy.on_shutdown(lambda: self.pub.publish(Twist()))
        rospy.Timer(rospy.Duration(1.0 / rate), self.tick)

    def on_colour(self, msg: Int8) -> None:
        self.colour = None if msg.data < 0 else Colour(msg.data)

    def on_scan(self, msg: LaserScan) -> None:
        self.ranges = np.asarray(msg.ranges, dtype=float)

    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        self.yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)

    def tick(self, _event) -> None:
        if self.ranges is None:
            return
        v, w = self.ctrl.step(self.colour, self.ranges, self.yaw)
        cmd = Twist()
        cmd.linear.x, cmd.angular.z = v, w
        self.pub.publish(cmd)


if __name__ == "__main__":
    rospy.init_node("colour_nav_controller")
    Node()
    rospy.spin()
