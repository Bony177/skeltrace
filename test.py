from ultralytics import YOLO
import cv2

# Load pose model
model = YOLO("yolov8n-pose.pt")

# Load image
image_path = r"C:\Users\bonyb\Downloads\crowd.png"
image = cv2.imread(image_path)

# Run detection
results = model(image)
result = results[0]

# Loop through detected people
for person in result.keypoints.xy:

    keypoints = person.cpu().numpy()

    # Skeleton connections
    skeleton = [
        (5, 7), (7, 9),
        (6, 8), (8, 10),
        (5, 6),
        (11, 12),
        (5, 11), (6, 12),
        (11, 13), (13, 15),
        (12, 14), (14, 16)
    ]

    # Draw joints
    for x, y in keypoints:
        cv2.circle(image, (int(x), int(y)), 4, (0, 255, 0), -1)

    # Draw skeleton lines
    for joint1, joint2 in skeleton:
        x1, y1 = keypoints[joint1]
        x2, y2 = keypoints[joint2]

        cv2.line(image,
                 (int(x1), int(y1)),
                 (int(x2), int(y2)),
                 (0, 255, 255), 2)

# Show result
cv2.imshow("Pose Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()