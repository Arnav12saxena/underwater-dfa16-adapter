"""Frozen Shallow-UWnet enhancer + optional DFA-16 adapter + frozen YOLOv8n.

Modes (parameter `mode`):
  detector_only     raw image straight to the detector
  enhancer          enhancer, no adapter
  enhancer_adapter  enhancer with the DFA-16 adapter
The node stops after `max_frames` processed frames and writes a CSV and a JSON summary.
"""
import csv
import json
import os
import sys
import time

import cv2
import numpy as np
import rclpy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Float32
from ultralytics import YOLO
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose


class TinyAdapter(nn.Module):
    def __init__(self, c, hidden, k):
        super().__init__()
        self.down = nn.Conv2d(c, hidden, k, padding=k // 2)
        self.act = nn.ReLU()
        self.up = nn.Conv2d(hidden, c, k, padding=k // 2)

    def forward(self, x):
        return x + self.up(self.act(self.down(x)))


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class PerceptionNode(Node):
    def __init__(self):
        super().__init__("perception_node")
        self.declare_parameter("assets_dir", os.path.expanduser("~/uw_ws/assets"))
        self.declare_parameter("mode", "enhancer_adapter")
        self.declare_parameter("adapter_file", "feat_h16_s0_lam1.pt")
        self.declare_parameter("detector_file", "yolov8n_raw.pt")
        self.declare_parameter("conf", 0.25)
        self.declare_parameter("max_frames", 200)
        self.declare_parameter("warmup", 20)
        self.declare_parameter("publish_annotated", True)
        self.declare_parameter("log_dir", os.path.expanduser("~/uw_ws/logs"))
        g = lambda k: self.get_parameter(k).value
        self.mode = g("mode")
        assert self.mode in ("detector_only", "enhancer", "enhancer_adapter"), self.mode
        self.conf, self.max_frames, self.warmup = float(g("conf")), int(g("max_frames")), int(g("warmup"))
        self.publish_annotated = bool(g("publish_annotated"))
        self.log_dir = g("log_dir")
        os.makedirs(self.log_dir, exist_ok=True)
        assets = g("assets_dir")
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dev_arg = 0 if self.dev.type == "cuda" else "cpu"
        torch.backends.cudnn.benchmark = True
        self.get_logger().info(f"device {self.dev}, mode {self.mode}")

        # enhancer (frozen)
        suwn = os.path.join(assets, "Shallow-UWnet")
        sys.path.insert(0, suwn)
        import model as uw_model  # Shallow-UWnet model.py
        obj = torch.load(os.path.join(suwn, "snapshots", "model.ckpt"), map_location="cpu", weights_only=False)
        if isinstance(obj, nn.Module):
            enh = obj
        else:
            enh = uw_model.UWnet()
            enh.load_state_dict(obj)
        if isinstance(enh, nn.DataParallel):
            enh = enh.module
        self.enh = enh.to(self.dev).eval()
        for p in self.enh.parameters():
            p.requires_grad_(False)

        # adapter (hooked into the input of the enhancer's output convolution)
        ck = torch.load(os.path.join(assets, g("adapter_file")), map_location="cpu", weights_only=False)
        sd = ck["state"]
        self.adapter = TinyAdapter(sd["down.weight"].shape[1], sd["down.weight"].shape[0], sd["down.weight"].shape[2])
        self.adapter.load_state_dict(sd)
        self.adapter = self.adapter.to(self.dev).eval()
        self.n_adapter = sum(p.numel() for p in self.adapter.parameters())
        outs = [m for m in self.enh.modules() if isinstance(m, nn.Conv2d) and m.out_channels == 3]
        assert len(outs) == 1 and outs[0].in_channels == 64, "cannot find the enhancer output conv"
        self.adapter_on = self.mode == "enhancer_adapter"
        outs[0].register_forward_pre_hook(self._pre)

        # detector (frozen)
        self.det = YOLO(os.path.join(assets, g("detector_file")))

        self.bridge = CvBridge()
        self.sub = self.create_subscription(Image, "/camera/image_raw", self.on_image, qos_profile_sensor_data)
        self.pub_det = self.create_publisher(Detection2DArray, "/uw/detections", 10)
        self.pub_img = self.create_publisher(Image, "/uw/annotated", 10)
        self.pub_lat = self.create_publisher(Float32, "/uw/latency_ms", 10)
        self.rows, self.count, self.done = [], 0, False

        # warm up the GPU so the first frames do not distort the timings
        dummy = np.zeros((480, 640, 3), np.uint8)
        for _ in range(3):
            self.process(dummy)
        self.get_logger().info("ready, waiting for /camera/image_raw")

    def _pre(self, module, inp):
        if self.adapter_on:
            return (self.adapter(inp[0]),)

    @torch.no_grad()
    def process(self, bgr):
        h, w = bgr.shape[:2]
        t0 = time.perf_counter()
        if self.mode != "detector_only":
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb).to(self.dev).permute(2, 0, 1).unsqueeze(0).float().div(255)
            x = TF.resize(x, [256, 256], antialias=True)
            y = self.enh(x).clamp(0, 1)
            y = F.interpolate(y, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1)
            out = (y[0].permute(1, 2, 0).float().cpu().numpy() * 255 + 0.5).astype(np.uint8)
            frame = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
        else:
            frame = bgr
        sync()
        t1 = time.perf_counter()
        res = self.det.predict(frame, imgsz=640, conf=self.conf, device=self.dev_arg, verbose=False)[0]
        sync()
        t2 = time.perf_counter()
        return res, (t1 - t0) * 1000, (t2 - t1) * 1000

    def on_image(self, msg):
        if self.done:
            return
        tstart = time.perf_counter()
        bgr = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        res, t_enh, t_det = self.process(bgr)

        arr = Detection2DArray()
        arr.header = msg.header
        if res.boxes is not None and len(res.boxes):
            xywh = res.boxes.xywh.cpu().numpy()
            cls = res.boxes.cls.cpu().numpy().astype(int)
            score = res.boxes.conf.cpu().numpy()
            for (cx, cy, bw, bh), c, s in zip(xywh, cls, score):
                d = Detection2D()
                d.header = msg.header
                try:
                    d.bbox.center.position.x, d.bbox.center.position.y = float(cx), float(cy)
                except AttributeError:  # older vision_msgs layout
                    d.bbox.center.x, d.bbox.center.y = float(cx), float(cy)
                d.bbox.size_x, d.bbox.size_y = float(bw), float(bh)
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id = str(res.names[c])
                hyp.hypothesis.score = float(s)
                d.results.append(hyp)
                arr.detections.append(d)
        self.pub_det.publish(arr)
        if self.publish_annotated:
            out = self.bridge.cv2_to_imgmsg(res.plot(), "bgr8")
            out.header = msg.header
            self.pub_img.publish(out)

        total = (time.perf_counter() - tstart) * 1000
        lat = Float32()
        lat.data = float(total)
        self.pub_lat.publish(lat)
        self.count += 1
        if self.count > self.warmup:
            self.rows.append((self.count, t_enh, t_det, total, len(arr.detections)))
        if self.count >= self.max_frames + self.warmup:
            self.finish()

    def finish(self):
        self.done = True
        a = np.array([r[1:] for r in self.rows])
        summary = dict(mode=self.mode, frames=len(self.rows), adapter_params=self.n_adapter,
                       enhancer_ms=float(a[:, 0].mean()), detector_ms=float(a[:, 1].mean()),
                       total_mean_ms=float(a[:, 2].mean()), total_median_ms=float(np.median(a[:, 2])),
                       total_p95_ms=float(np.percentile(a[:, 2], 95)), fps=float(1000.0 / a[:, 2].mean()),
                       mean_detections=float(a[:, 3].mean()))
        with open(os.path.join(self.log_dir, f"latency_{self.mode}.csv"), "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["frame", "enhancer_ms", "detector_ms", "total_ms", "n_detections"])
            wr.writerows(self.rows)
        with open(os.path.join(self.log_dir, f"summary_{self.mode}.json"), "w") as f:
            json.dump(summary, f, indent=2)
        self.get_logger().info("SUMMARY " + json.dumps(summary))


def main():
    rclpy.init()
    node = PerceptionNode()
    try:
        while rclpy.ok() and not node.done:
            rclpy.spin_once(node, timeout_sec=0.1)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == "__main__":
    main()
