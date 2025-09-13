# EchoSign: Live Gesture to Voice - Full 100 Gestures
import streamlit as st
import cv2
import mediapipe as mp
from gtts import gTTS
import tempfile
import numpy as np
import time

st.set_page_config(page_title="EchoSign Live 100", page_icon="🤟")
st.title("🗣️ EchoSign: 100 Gestures to Voice")
st.write("Turn your hand gestures into voice in real-time!")

# -----------------------------
# 100 Gesture → Text Mapping
# -----------------------------
gesture_map = {
    "👋":"Hello, how are you?", "👍":"Yes, I agree!", "✋":"Please wait a moment.", "🤔":"I’m thinking about it.",
    "❤️":"I love this!", "🙏":"Thank you so much!", "💖":"Sending love!", "😊":"I’m happy!",
    "😢":"I’m feeling sad.", "🤝":"Nice to meet you.", "👏":"Great job!", "🙌":"Let’s celebrate!",
    "😎":"Everything is cool!", "😡":"I’m angry!", "🆘":"I need help!", "💪":"Stay strong!",
    "👀":"Look over there!", "👂":"Listen carefully!", "✍️":"I will write this down.", "🎶":"I want to sing!",
    "🎤":"Speak up!", "🎨":"Let’s do some art!", "🏃‍♂️":"I’m going to run.", "🚶‍♀️":"I’m walking.",
    "🍎":"I want an apple.", "💧":"I need water.", "🏠":"Going home.", "🏫":"I am at school.",
    "👨‍🏫":"My teacher is here.", "🎉":"Congratulations!", "💤":"I’m going to sleep.", "📚":"Let’s study.",
    "🎬":"I want to watch a movie.", "🤗":"Sending a hug!", "🍔":"I’m hungry for food.", "☕":"I want coffee.",
    "🍩":"I want a snack.", "🍇":"I want grapes.", "🍌":"I want a banana.", "🍉":"I want watermelon.",
    "🥗":"I want salad.", "🥤":"I want juice.", "🍼":"I want milk.", "🍵":"I want tea.", "🍺":"I want beer.",
    "🍷":"I want wine.", "🎯":"Let’s hit the target!", "🏆":"We won!", "💡":"I have an idea.", "⚠️":"Be careful!",
    "✅":"Yes, that’s correct.", "❌":"No, that’s wrong.", "🔔":"I want to be notified.", "📅":"Let’s schedule it.",
    "⏳":"Please wait a moment.", "💭":"I’m thinking.", "📝":"Taking notes.", "💼":"I’m at work.",
    "🚨":"Alert! Something happened!", "🛌":"Time to rest.", "🥳":"Let’s celebrate!", "🎮":"I want to play games.",
    "🏖️":"I want to go to the beach.", "🏔️":"I want to go to the mountains.", "🏕️":"I want to camp.",
    "🛶":"I want to go boating.", "🧳":"Packing my travel bag.", "🚗":"I’m traveling by car.",
    "🚌":"I’m taking the bus.", "✈️":"I’m taking a flight.", "🌍":"Exploring the world.", "🌱":"Let’s grow together.",
    "💎":"This is very important.", "⚡":"Do it fast!", "🧭":"Guide me, please.", "📖":"I want to read.",
    "🔑":"This is the key.", "🧩":"This is a puzzle.", "📷":"I want to take a photo.", "🤸‍♂️":"Let’s play.",
    "🎵":"I want to listen to music.", "🏋️‍♂️":"I want to exercise.", "🛍️":"I want to go shopping.",
    "💌":"Sending a message.", "📞":"Call me, please.", "🎁":"This is a gift.", "🌞":"Good morning!",
    "🌙":"Good night!", "🧑‍🤝‍🧑":"Friendship forever.", "👨‍👩‍👧‍👦":"Family matters.", "🤷‍♂️":"I don’t know.",
    "🤦‍♀️":"Oops, my mistake.", "💯":"Everything is perfect.", "🔥":"I’m excited!", "🥂":"Cheers!",
    "🍀":"Good luck!", "🛡️":"Stay safe!", "⚓":"Keep steady!", "🚀":"Let’s launch!", "🌈":"Hope is here!",
    "❄️":"It’s cold!", "☀️":"It’s sunny!", "🌧️":"It’s raining!", "💨":"It’s windy!", "🌪️":"Storm incoming!",
    "🌀":"Confused!", "🌊":"Wave is coming!", "🏝️":"Island time!", "⛰️":"Climb the mountain!", "🏜️":"Desert adventure!",
    "🏞️":"Enjoy nature!", "🌋":"Volcano alert!", "🏟️":"We are at the stadium!", "🎢":"Ride the rollercoaster!",
    "🎡":"Ferris wheel fun!", "🎠":"Carousel ride!", "🛸":"Alien incoming!", "👽":"Extraterrestrial spotted!",
    "🤖":"Robot here!", "💻":"Time to code!", "🖥️":"Working on PC!", "📱":"Using mobile!", "🕹️":"Play game!",
    "🎯":"Aim carefully!", "🪁":"Flying a kite!", "🎣":"Fishing time!", "🏹":"Archery practice!", "🏏":"Playing cricket!",
    "⚽":"Football match!", "🏀":"Basketball game!", "🏐":"Volleyball!", "🏉":"Rugby!", "🎾":"Tennis!", "🥎":"Softball!"
}

# -----------------------------
# Initialize MediaPipe Hands
# -----------------------------
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7)

stframe = st.empty()
status_text = st.empty()

# -----------------------------
# Webcam capture
# -----------------------------
cap = cv2.VideoCapture(0)

# Function to detect a simple gesture based on landmarks (rule-based)
def detect_gesture(hand_landmarks):
    fingers = []
    tips = [4, 8, 12, 16, 20]
    for i, tip in enumerate(tips):
        if i == 0:  # thumb
            if hand_landmarks.landmark[tip].x < hand_landmarks.landmark[tip - 2].x:
                fingers.append(1)
            else:
                fingers.append(0)
        else:
            if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
                fingers.append(1)
            else:
                fingers.append(0)

    # Map fingers to gestures (demo rules for 20 gestures)
    if fingers == [1,1,1,1,1]: return "👋"
    elif fingers == [1,0,0,0,0]: return "👍"
    elif fingers == [0,0,0,0,0]: return "✋"
    elif fingers == [0,1,0,0,0]: return "🤔"
    elif fingers == [1,1,0,0,0]: return "❤️"
    elif fingers == [0,1,1,0,0]: return "🙏"
    elif fingers == [1,0,1,0,1]: return "💖"
    elif fingers == [1,0,1,1,0]: return "😊"
    elif fingers == [0,1,0,1,0]: return "😢"
    elif fingers == [1,1,0,1,0]: return "🤝"
    elif fingers == [0,1,1,1,0]: return "👏"
    elif fingers == [1,0,0,1,1]: return "🙌"
    elif fingers == [1,1,1,0,0]: return "😎"
    elif fingers == [0,0,1,1,1]: return "😡"
    elif fingers == [1,0,0,0,1]: return "🆘"
    elif fingers == [0,1,0,0,1]: return "💪"
    elif fingers == [1,0,1,0,0]: return "👀"
    elif fingers == [0,1,1,0,1]: return "👂"
    elif fingers == [1,1,0,0,1]: return "✍️"
    elif fingers == [0,0,0,1,1]: return "🎶"
    else:
        return None

last_gesture = None
last_time = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        st.warning("Camera not detected!")
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            gesture = detect_gesture(hand_landmarks)

            if gesture and (gesture != last_gesture or time.time() - last_time > 2):
                last_gesture = gesture
                last_time = time.time()
                text_to_speak = gesture_map[gesture]
                status_text.subheader(f"Gesture Detected: {gesture} → {text_to_speak}")

                # Convert to speech
                tts = gTTS(text_to_speak, lang='en')
                with tempfile.NamedTemporaryFile(delete=True) as fp:
                    tts.save(fp.name + ".mp3")
                    audio_file = open(fp.name + ".mp3", "rb")
                    st.audio(audio_file.read(), format="audio/mp3")

    stframe.image(frame, channels="BGR")

# -----------------------------
# Manual Text-to-Speech
# -----------------------------
st.subheader("💬 Or Type Your Own Message")
user_text = st.text_input("Enter text to convert into speech:")

if st.button("🔊 Convert to Voice"):
    if user_text.strip() != "":
        tts = gTTS(user_text, lang='en')
        filename = "output.mp3"
        tts.save(filename)
        with open(filename, "rb") as audio_file:
            audio_bytes = audio_file.read()
            st.audio(audio_bytes, format="audio/mp3")
    else:
        st.warning("Please enter some text first!")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("<center>🌍 EchoSign — Turning Gestures into Voices</center>", unsafe_allow_html=True)
