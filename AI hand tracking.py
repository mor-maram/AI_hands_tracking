'''
Maram Mohammed Zayed
2213001137
Simple AI hand recognition
with
OK
HI
and rock
'''
#import the libraries
#instal:opencv and mediapipe
import cv2
import mediapipe as mp

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

cap = cv2.VideoCapture(0)
hands = mp_hands.Hands()

while True:
    data, image = cap.read()
    image = cv2.cvtColor(cv2.flip(image, 1), cv2.COLOR_BGR2RGB)
    results = hands.process(image)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS)

            # Landmark coordinates
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            middle_tip = hand_landmarks.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
            ring_tip = hand_landmarks.landmark[mp_hands.HandLandmark.RING_FINGER_TIP]
            pinky_tip = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_TIP]

            thumb_ip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_IP]
            index_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP]
            pinky_mcp = hand_landmarks.landmark[mp_hands.HandLandmark.PINKY_MCP]


            # Normalize coordinates to be in the range [0, 1]
            def normalized_landmark(lm):
                return int(lm.x * image.shape[1]), int(lm.y * image.shape[0])


            thumb_tip_coords = normalized_landmark(thumb_tip)
            index_tip_coords = normalized_landmark(index_tip)
            middle_tip_coords = normalized_landmark(middle_tip)
            ring_tip_coords = normalized_landmark(ring_tip)
            pinky_tip_coords = normalized_landmark(pinky_tip)

            thumb_ip_coords = normalized_landmark(thumb_ip)
            index_mcp_coords = normalized_landmark(index_mcp)
            pinky_mcp_coords = normalized_landmark(pinky_mcp)


            # Calculate distances
            def distance(p1, p2):
                return ((p1[0] - p2[0]) * 2 + (p1[1] - p2[1])) * 0.5




            thumb_index_dist = distance(thumb_tip_coords, index_tip_coords)
            middle_ring_dist = distance(middle_tip_coords, ring_tip_coords)
            index_pinky_dist = distance(index_tip_coords, pinky_tip_coords)

            # OK sign detection (thumb tip close to index tip)
            if thumb_index_dist < 40:
                cv2.putText(image, "OK", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)

            # HI sign detection (all fingers extended)
            if all(landmark.y < thumb_ip.y for landmark in [index_tip, middle_tip, ring_tip, pinky_tip]):
                cv2.putText(image, "HI", (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)

            # Rock sign detection (index and pinky extended, others curled)
            if (index_tip.y < index_mcp.y and pinky_tip.y < pinky_mcp.y and
                    thumb_tip.y > thumb_ip.y and middle_tip.y > index_mcp.y and ring_tip.y > pinky_mcp.y):
                cv2.putText(image, "Rock", (10, 210), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3, cv2.LINE_AA)

    cv2.imshow('handtracker', image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


