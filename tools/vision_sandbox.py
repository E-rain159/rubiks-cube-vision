import cv2
import numpy as np
import sys

def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 2)
    edges = cv2.Canny(blurred, 20, 60)
    combined = cv2.bitwise_or(edges, thresh)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    closed = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 400 < area < 10000:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.05 * peri, True)
            if len(approx) == 4:
                x, y, w, h = cv2.boundingRect(approx)
                aspect_ratio = float(w)/h
                if 0.7 <= aspect_ratio <= 1.3:
                    if cv2.isContourConvex(approx):
                        candidates.append(approx)
                        
    valid_facelets = []
    for i, c1 in enumerate(candidates):
        M1 = cv2.moments(c1)
        if M1["m00"] == 0: continue
        cx1 = int(M1["m10"] / M1["m00"])
        cy1 = int(M1["m01"] / M1["m00"])
        area1 = cv2.contourArea(c1)
        
        neighbors = 0
        for j, c2 in enumerate(candidates):
            if i == j: continue
            M2 = cv2.moments(c2)
            if M2["m00"] == 0: continue
            cx2 = int(M2["m10"] / M2["m00"])
            cy2 = int(M2["m01"] / M2["m00"])
            area2 = cv2.contourArea(c2)
            
            # Check area similarity
            if min(area1, area2) / max(area1, area2) > 0.4:
                # Check distance
                dist = np.sqrt((cx1 - cx2)**2 + (cy1 - cy2)**2)
                expected_dist = np.sqrt(area1)
                # Should be close (adjacent)
                if dist < expected_dist * 2.5:
                    neighbors += 1
                    
        # Facelet should have at least 2 neighbors (corner), up to 4 (center)
        if neighbors >= 2:
            valid_facelets.append(c1)

    result = frame.copy()
    for f in valid_facelets:
        cv2.drawContours(result, [f], -1, (0, 255, 0), 2)
        
    return result

if __name__ == "__main__":
    video_path = "Screen Video.mp4"
    cap = cv2.VideoCapture(video_path)
    # skip some frames to get a good one
    for _ in range(60):
        ret, frame = cap.read()
    
    if ret:
        frame = cv2.resize(frame, (800, int(800 * frame.shape[0] / frame.shape[1])))
        res = process_frame(frame)
        cv2.imwrite("debug.jpg", res)
        print("Saved debug.jpg")
    cap.release()
