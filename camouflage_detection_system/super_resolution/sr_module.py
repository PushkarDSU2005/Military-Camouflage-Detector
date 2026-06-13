import os
import cv2
import numpy as np

# Note: Requires `pip install realesrgan` and `basicsr`
try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from realesrgan import RealESRGANer
    REAL_ESRGAN_AVAILABLE = True
except ImportError:
    REAL_ESRGAN_AVAILABLE = False
    print("Warning: realesrgan package not found. Super Resolution will be disabled.")

class SuperResolutionModule:
    def __init__(self, enable=True, model_path=None, scale=4):
        self.enable = enable and REAL_ESRGAN_AVAILABLE
        self.scale = scale
        self.upsampler = None
        
        if self.enable:
            print("Initializing Real-ESRGAN Super Resolution Module...")
            # Default to RealESRGAN_x4plus.pth if no path provided
            # The weights will be automatically downloaded by the library if not present locally
            model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
            self.upsampler = RealESRGANer(
                scale=self.scale,
                model_path=model_path if model_path else 'https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth',
                model=model,
                tile=0,        # Set > 0 for limited GPU memory
                tile_pad=10,
                pre_pad=0,
                half=True      # Use FP16
            )
            print("Super Resolution Module Initialized.")
        else:
            if enable:
                print("Super Resolution requested but packages are missing. Skipping enhancement.")

    def enhance(self, frame):
        if not self.enable or self.upsampler is None:
            return frame
        
        try:
            # frame should be in BGR format (OpenCV default)
            output, _ = self.upsampler.enhance(frame, outscale=self.scale)
            return output
        except Exception as e:
            print(f"Error during super resolution: {e}")
            return frame
