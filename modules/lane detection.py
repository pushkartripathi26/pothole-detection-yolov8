import cv2
import numpy as np
def filter_lines(lines):
    left = []
    right = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        slope = (y2 - y1) / (x2 - x1 + 0.001)

        if abs(slope) < 0.5:
            continue

        if slope < 0:
            left.append(line)
        else:
            right.append(line)

    return left, right

def process_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    height, width = edges.shape
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height),
        (width, height),
        (width // 2, height // 2)
    ]], np.int32)

    cv2.fillPoly(mask, polygon, 255)
    cropped = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        cropped,
        2,
        np.pi / 180,
        100,
        minLineLength=40,
        maxLineGap=5
    )

    if lines is not None:
        left_lines, right_lines = filter_lines(lines)


        for line in left_lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        for line in right_lines:
            x1, y1, x2, y2 = line[0]
            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

        left_count = len(left_lines)
        right_count = len(right_lines)

        if left_count == 0 and right_count == 0:
            confidence = 0
        else:
            balance = min(left_count, right_count) / (max(left_count, right_count) + 0.001)
            strength = min((left_count + right_count) / 10, 1.0)

            confidence = 0.6 * strength + 0.4 * balance

            brightness = np.mean(gray)

            if brightness > 150 and left_count > 2 and right_count > 2:
                confidence = confidence * 0.6 + 0.4
            elif brightness > 90:
                confidence = confidence * 0.75 + 0.15
            else:
                confidence = confidence * 0.6

        confidence = max(0, min(confidence, 1.0))

        # ---- DISPLAY ----
        cv2.putText(frame, f"Confidence: {confidence:.2f}",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 255, 0), 2)

    return frame
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Error: Video not opening")
    exit()

while cap.isOpened():
    ret, frame = cap.read()

    if not ret or frame is None:
        break

    output = process_frame(frame)

    cv2.imshow("Lane Detection", output)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()