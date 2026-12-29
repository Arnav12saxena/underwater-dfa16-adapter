"""Streams still images (for example DUO test images) as a camera topic."""
import glob
import os

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image


class ImagePublisher(Node):
    def __init__(self):
        super().__init__("image_publisher")
        self.declare_parameter("image_dir", os.path.expanduser("~/uw_ws/assets/test_images"))
        self.declare_parameter("rate_hz", 5.0)
        self.declare_parameter("topic", "/camera/image_raw")
        image_dir = self.get_parameter("image_dir").value
        rate = float(self.get_parameter("rate_hz").value)
        topic = self.get_parameter("topic").value
        files = []
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            files += glob.glob(os.path.join(image_dir, ext))
        self.files = sorted(files)
        if not self.files:
            raise RuntimeError(f"no images found in {image_dir}")
        self.bridge = CvBridge()
        self.i = 0
        self.pub = self.create_publisher(Image, topic, 10)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f"publishing {len(self.files)} images to {topic} at {rate} Hz")

    def tick(self):
        img = cv2.imread(self.files[self.i % len(self.files)])
        self.i += 1
        if img is None:
            return
        msg = self.bridge.cv2_to_imgmsg(img, "bgr8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "camera"
        self.pub.publish(msg)


def main():
    rclpy.init()
    node = ImagePublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
