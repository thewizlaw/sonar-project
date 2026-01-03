import cv2
import os

video_path = "sonar_video.mp4"   #  video file
output_dir = "sonar_frames"      # folder to save frames
save_every = 10                  # save 1 frame every 10 frames

os.makedirs(output_dir, exist_ok=True)

cap = cv2.VideoCapture(video_path)

frame_id = 0
saved_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if frame_id % save_every == 0:
        filename = f"frame_{saved_id:04d}.jpg"
        cv2.imwrite(os.path.join(output_dir, filename), frame)
        saved_id += 1

    frame_id += 1

cap.release()
print(f"Done! {saved_id} frames extracted.")
