import cv2
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Load YOLO model
model = YOLO("yolov8n.pt")

tracker = DeepSort(max_age=30)

cap = cv2.VideoCapture(0)

entry_line = 300

people_inside = 0
total_in = 0
total_out = 0

# Store previous positions
track_positions = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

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

        # Save previous position
        if track_id in track_positions:
            prev_y = track_positions[track_id]

            # Moving Down → ENTRY
            if prev_y < entry_line and center_y >= entry_line:
                total_in += 1
                people_inside += 1

            # Moving Up → EXIT
            elif prev_y > entry_line and center_y <= entry_line:
                total_out += 1
                people_inside -= 1
                if people_inside < 0:
                    people_inside = 0

        track_positions[track_id] = center_y

        # Draw box
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame, f"ID: {track_id}", (x1, y1-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    # Draw entry line
    cv2.line(frame, (0, entry_line),
             (frame.shape[1], entry_line), (0,0,255), 2)

    # Display stats
    cv2.putText(frame, f"IN: {total_in}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.putText(frame, f"OUT: {total_out}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,0,255), 2)

    cv2.putText(frame, f"INSIDE: {people_inside}", (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 3)

    cv2.imshow("AI Mall Crowd Monitoring", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
