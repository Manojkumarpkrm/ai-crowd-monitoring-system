import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

model = YOLO("yolov8n.pt")
tracker = DeepSort(max_age=30)

total_in = 0
total_out = 0

track_positions = {}
entry_line = 300
video_source = 0


def set_video_source(source):
    global video_source, total_in, total_out, track_positions
    video_source = source
    total_in = 0
    total_out = 0
    track_positions = {}


def generate_frames():
    global total_in, total_out

    cap = cv2.VideoCapture(video_source)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.resize(frame, (800, 600))

        results = model(frame)
        detections = []

        for result in results:
            for box in result.boxes:
                cls = int(box.cls[0])
                if cls == 0:
                    x1, y1, x2, y2 = box.xyxy[0]
                    conf = float(box.conf[0])
                    detections.append(([x1, y1, x2-x1, y2-y1], conf, 'person'))

        tracks = tracker.update_tracks(detections, frame=frame)

        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()
            x1, y1, x2, y2 = map(int, ltrb)

            center_y = (y1 + y2) // 2

            if track_id in track_positions:
                prev_y = track_positions[track_id]

                if prev_y < entry_line and center_y >= entry_line:
                    total_in += 1

                elif prev_y > entry_line and center_y <= entry_line:
                    total_out += 1

            track_positions[track_id] = center_y

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        inside_count = total_in - total_out
        if inside_count < 0:
            inside_count = 0

        cv2.line(frame, (0, entry_line),
                 (frame.shape[1], entry_line), (0, 0, 255), 2)

        cv2.putText(frame, f"IN: {total_in}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.putText(frame, f"OUT: {total_out}", (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.putText(frame, f"INSIDE: {inside_count}", (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    cap.release()
