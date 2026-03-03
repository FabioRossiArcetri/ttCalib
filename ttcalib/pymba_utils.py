#!/usr/bin/env python3
import os
import time
import numpy as np

import vmbpy
from vmbpy import VmbSystem, Camera, PixelFormat

# Fix Python 3.12 incompatibility with vmbpy's runtime type checker
import vmbpy.util.runtime_type_check as _rtc
_rtc.get_type_hints = lambda f: {}

os.add_dll_directory(r"C:\Program Files\Allied Vision\Vimba X\bin")

class VimbaWrapper:

    def __init__(self, name=""):
        self.name = name
        self.vmb = None
        self.cam = None
        self.exposure_us = None

    def initialize(self, exposure_us):
        self.exposure_us = exposure_us
        self.vmb = VmbSystem.get_instance()
        self.vmb.__enter__()

        cameras = self.vmb.get_all_cameras()
        if not cameras:
            self.vmb.__exit__(None, None, None)
            raise RuntimeError("No Allied Vision cameras found.")

        self.cam = cameras[0]
        self.cam.__enter__()

        self._configure_camera()
        self.set_exposure_time(exposure_us)

    def _configure_camera(self):
        if self.cam is None:
            return
        try:
            self.cam.UserSetSelector.set("Default")
            self.cam.UserSetLoad.run()
        except Exception:
            pass
        try:
            self.cam.set_pixel_format(PixelFormat.Mono12)
        except Exception:
            pass
        try:
            self.cam.TriggerMode.set("Off")
        except Exception:
            pass

    def get_frame(self, timeout_ms=5000):
        """Grab a single frame using the official generator pattern."""
        if self.cam is None:
            raise RuntimeError("Camera not initialized.")

        for frame in self.cam.get_frame_generator(limit=1, timeout_ms=timeout_ms):
            img = frame.as_numpy_ndarray()
            return np.squeeze(img).copy()

    def set_exposure_time(self, exposure_us):
        self.exposure_us = exposure_us
        if self.cam is None:
            return
        try:
            self.cam.ExposureTime.set(exposure_us)
        except Exception:
            try:
                self.cam.ExposureTimeAbs.set(exposure_us)
            except Exception:
                print("Failed to set exposure time.")
        time.sleep(0.05)

    def get_exposure_time(self):
        if self.cam is None:
            return None
        try:
            return self.cam.ExposureTime.get()
        except Exception:
            try:
                return self.cam.ExposureTimeAbs.get()
            except Exception:
                return None

    def configure_trigger(self, mode="Freerun"):
        if self.cam is None:
            return
        try:
            if mode == "Freerun":
                self.cam.TriggerMode.set("Off")
            elif mode == "Line1":
                self.cam.TriggerSelector.set("FrameStart")
                self.cam.TriggerSource.set("Line1")
                self.cam.TriggerMode.set("On")
        except Exception as e:
            print(f"Trigger configuration failed: {e}")

    def close(self):
        if self.cam is not None:
            try:
                self.cam.__exit__(None, None, None)
            except Exception:
                pass
            self.cam = None
        if self.vmb is not None:
            try:
                self.vmb.__exit__(None, None, None)
            except Exception:
                pass
            self.vmb = None
        print("Camera closed.")
        