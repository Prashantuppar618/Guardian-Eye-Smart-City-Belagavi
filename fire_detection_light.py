import cv2
import numpy as np

def detect_fire(frame):
    # Convert frame to HSV color space
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Define fire color range (orange-yellow)
    lower = np.array([10, 50, 50])
    upper = np.array([35, 255, 255])

    # Create mask for fire-like regions
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.GaussianBlur(mask, (15, 15), 0)

    # Count fire-colored pixels
    fire_pixels = cv2.countNonZero(mask)

    # Return True if enough fire-like area detected
    return fire_pixels > 2000
