import cv2
import os

image_folder = "runs/detect/predict3"
output_video = "sonar_detection_output_ModelB.mp4"

images = sorted([
    img for img in os.listdir(image_folder)
    if img.endswith(".jpg")
])

first_frame = cv2.imread(os.path.join(image_folder, images[0]))
height, width, _ = first_frame.shape

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video = cv2.VideoWriter(output_video, fourcc, 25, (width, height))

for image in images:
    frame = cv2.imread(os.path.join(image_folder, image))
    video.write(frame)

video.release()
print("Output video saved as", output_video)
