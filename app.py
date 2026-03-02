from flask import Flask, render_template, request
from ultralytics import YOLO
import cv2
import os
import uuid

app = Flask(__name__)

# Load model once
model = YOLO("yolov8n-pose.pt")

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


@app.route("/", methods=["GET", "POST"])
def index():
    result_image = None

    if request.method == "POST":
        file = request.files["image"]

        if file:
            filename = str(uuid.uuid4()) + ".jpg"
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)

            image = cv2.imread(filepath)

            results = model(image)
            result = results[0]

            for person in result.keypoints.xy:
                keypoints = person.cpu().numpy()

                skeleton = [
                    (5, 7), (7, 9),
                    (6, 8), (8, 10),
                    (5, 6),
                    (11, 12),
                    (5, 11), (6, 12),
                    (11, 13), (13, 15),
                    (12, 14), (14, 16)
                ]

                for x, y in keypoints:
                    cv2.circle(image, (int(x), int(y)), 4, (0, 255, 0), -1)

                for j1, j2 in skeleton:
                    x1, y1 = keypoints[j1]
                    x2, y2 = keypoints[j2]

                    cv2.line(image,
                             (int(x1), int(y1)),
                             (int(x2), int(y2)),
                             (0, 255, 255), 2)

            cv2.imwrite(filepath, image)
            result_image = filename

    return render_template("index.html", result_image=result_image)


if __name__ == "__main__":
    app.run(debug=True)