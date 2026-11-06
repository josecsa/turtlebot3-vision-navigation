#!/usr/bin/env python3
"""Publish the dominant floor colour seen by the camera on /colour_nav/colour (-1 = none)."""

import cv2
import numpy as np
import rospy
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import Int8

from colour_nav.vision import classify


def main() -> None:
    rospy.init_node("colour_nav_camera")
    pub = rospy.Publisher("/colour_nav/colour", Int8, queue_size=1)

    def on_image(msg: CompressedImage) -> None:
        image = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR)
        colour = classify(image)
        pub.publish(Int8(-1 if colour is None else int(colour)))

    rospy.Subscriber("/camera/rgb/image_raw/compressed", CompressedImage, on_image, queue_size=1)
    rospy.spin()


if __name__ == "__main__":
    main()
