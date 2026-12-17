"""Reads the cameras continuously in a thread: the last images for the policy, and a video of each camera."""

import threading
import time

import cv2

FPS = 15


class Cameras:
    def __init__(self, read):
        """read: function that waits for the next images, {camera: BGR or BGRA}"""
        self.read = read
        self.images, self.count, self.error = {}, 0, None
        self.new = threading.Condition()
        self.folder, self.videos, self.start = None, {}, 0.0
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self):
        while self.error is None:
            try:
                images = self.read()
            except Exception as e:
                images, self.error = {}, e
            with self.new:
                self.images, self.count = images, self.count + 1
                self.new.notify_all()
                if self.folder is not None:
                    self.write(images)

    def next(self):
        """the images that arrive after the call"""
        with self.new:
            goal = self.count + 1
            if not self.new.wait_for(lambda: self.count >= goal or self.error, timeout=5):
                raise RuntimeError("the cameras do not send images any more")
            if self.error:
                raise RuntimeError(f"cameras: {self.error}")
            return self.images

    def record(self, folder):
        with self.new:
            self.folder, self.start = folder, time.time()

    def write(self, images):
        due = int((time.time() - self.start) * FPS) + 1
        for name, image in images.items():
            if name not in self.videos:
                size = (image.shape[1], image.shape[0])
                path = str(self.folder / f"{name}.mp4")
                self.videos[name] = [
                    cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, size),
                    0,
                ]
            video = self.videos[name]
            # as many images as the time that has passed: the video has the real speed
            for _ in range(due - video[1]):
                video[0].write(image[..., :3].copy())
            video[1] = max(video[1], due)

    def stop(self):
        with self.new:
            for video, _ in self.videos.values():
                video.release()
            self.folder, self.videos = None, {}
