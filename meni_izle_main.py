import cv2
import threading
import time
import speech_recognition as sr
import numpy as np

# --- CONFIG ---
TRIGGER_PHRASE = "start"   # yalnız "start" sözü izləməni işə salsın
STOP_PHRASES = {"stop", "dayan", "bitir"}
CAMERA_INDEX = 1
REINIT_COOLDOWN = 1.0  # saniyə
# --------------


def start_tracking(get_frame, stop_event):
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    tracker = None
    last_reinit = 0

    while not stop_event.is_set():
        ret, frame = get_frame()
        if not ret or frame is None:
            break

        frame_disp = frame.copy()

        if tracker is None:
            now = time.time()
            if now - last_reinit < REINIT_COOLDOWN:
                cv2.putText(frame_disp, "Detecting...", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            else:
                rects, _ = hog.detectMultiScale(frame, winStride=(8, 8),
                                                padding=(8, 8), scale=1.05)
                if len(rects) > 0:
                    best = max(rects, key=lambda r: r[2] * r[3])
                    x, y, w, h = best
                    try:
                        t = cv2.TrackerCSRT_create()
                    except AttributeError:
                        t = cv2.legacy.TrackerCSRT_create()
                    ok = t.init(frame, (x, y, w, h))
                    if ok:
                        tracker = t
                        print("Tracker initialized:", (x, y, w, h))
                    else:
                        last_reinit = now
                else:
                    cv2.putText(frame_disp, "No person detected", (10, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        else:
            ok, bbox = tracker.update(frame)
            if ok:
                x, y, w, h = [int(v) for v in bbox]
                cv2.rectangle(frame_disp, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame_disp, "Tracking", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            else:
                print("Tracker lost. Will re-detect.")
                tracker = None
                last_reinit = time.time()

        cv2.imshow("Meni Izle - Tracking", frame_disp)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC
            stop_event.set()
            break

    cv2.destroyWindow("Meni Izle - Tracking")
    print("Tracking thread exiting.")


def microphone_listener(start_event, stop_event, exit_event):
    r = sr.Recognizer()
    try:
        mic = sr.Microphone(2)  # lazım olsa 0 edin
    except Exception as e:
        print("Mikrofon aça bilmədi:", e)
        return

    while not exit_event.is_set():
        with mic as source:
            r.adjust_for_ambient_noise(source, duration=0.5)
            print("🎤 Mikrofon açıldı. 5 saniyəlik fraqment dinlənir...")
            try:
                # 5 saniyəlik fraqment götür
                audio = r.record(source, duration=5)
            except Exception as e:
                print("Audio xətası:", e)
                continue

        # Mikrofon artıq bağlıdır (record artıq blocking deyil)
        try:
            text = r.recognize_google(audio, language="tr-TR")
            text = text.lower().strip()
            print("Eşidildi raw:", repr(text))

            if "start" in text:
                print("✅ 'start' tapıldı: tracking start")
                start_event.set()
                stop_event.clear()
            elif any(sp in text for sp in STOP_PHRASES):
                print("🛑 Stop sözü tapıldı")
                stop_event.set()
                start_event.clear()

        except sr.UnknownValueError:
            print("Heç nə anlamadım...")
        except sr.RequestError as e:
            print("Speech API xətası:", e)
        except Exception as e:
            print("Tanıma xətası:", e)

        print("🎤 Mikrofon bağlandı, 1 saniyə sonra yenidən açılacaq...\n")
        time.sleep(1)



def main():
    start_event = threading.Event()
    stop_tracking_event = threading.Event()
    exit_event = threading.Event()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Kamera açıla bilmədi.")
        return

    frame_lock = threading.Lock()
    last_frame = {"ret": False, "frame": None}

    def get_frame():
        with frame_lock:
            return last_frame["ret"], last_frame["frame"].copy() if last_frame["frame"] is not None else (False, None)

    mic_thread = threading.Thread(target=microphone_listener,
                                  args=(start_event, stop_tracking_event, exit_event),
                                  daemon=True)
    mic_thread.start()

    tracking_thread = None
    print("Kamera loop başladı. ESC ilə proqramı dayandıra bilərsən.")

    try:
        while not exit_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break

            with frame_lock:
                last_frame["ret"] = ret
                last_frame["frame"] = frame

            if not start_event.is_set() or stop_tracking_event.is_set():
                hint = "Say 'start' to begin tracking"
                display = frame.copy()
                cv2.putText(display, hint, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.imshow("Meni Izle - Tracking", display)

            if start_event.is_set() and (tracking_thread is None or not tracking_thread.is_alive()):
                stop_tracking_event.clear()
                tracking_stop_event = threading.Event()

                def monitor_stop():
                    while True:
                        if stop_tracking_event.is_set() or exit_event.is_set():
                            tracking_stop_event.set()
                            break
                        time.sleep(0.1)

                threading.Thread(target=monitor_stop, daemon=True).start()
                tracking_thread = threading.Thread(target=start_tracking,
                                                   args=(get_frame, tracking_stop_event),
                                                   daemon=True)
                tracking_thread.start()
                print("Tracking thread started.")

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                print("ESC basıldı — çıxış edilir.")
                exit_event.set()
                start_event.clear()
                stop_tracking_event.set()
                break

            time.sleep(0.01)

    finally:
        exit_event.set()
        stop_tracking_event.set()
        start_event.clear()
        cap.release()
        cv2.destroyAllWindows()
        print("Main exiting.")


if __name__ == "__main__":
    main()
