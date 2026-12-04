"""Know Thyself: a robot arm that learns its own body and plans around obstacles with it."""
import os

# Windows webcams: OpenCV's Media Foundation backend with hardware transforms took ~22 s
# per open/set (70 s to the first frame, Logitech C920, Dec 4); without them ~3 s.
# Only works if set BEFORE cv2 is first imported, so import knowthyself before cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
