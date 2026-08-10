"""
=======================================================================
APLIKASI DETEKSI OBJEK YOLO - Webcam & File Upload
=======================================================================
Jalankan langsung dari terminal VS Code:
    python app.py

Menu interaktif akan muncul untuk memilih:
    1. Deteksi via Webcam (real-time)
    2. Deteksi via File Upload (gambar/video)
    3. Ganti Model
    4. Keluar

Pastikan sudah install dependency:
    pip install ultralytics opencv-python matplotlib
=======================================================================
"""

import os
import time
import cv2
import matplotlib.pyplot as plt
from ultralytics import YOLO

try:
    from tkinter import Tk, filedialog
    TKINTER_AVAILABLE = True
except ImportError:
    TKINTER_AVAILABLE = False


# =====================================================
# KONFIGURASI
# =====================================================
DEFAULT_MODEL_PATH = "C:\\Users\\ASUS\\Documents\\Iyo\\Kuliah\\Ekstensi S1\\Semester 4\\Hasil\\yolo11n_final\\train_yolov11_lr_batch_experiment_exp1_epochs_150\\weights\\best.pt" # sesuaikan path model default
DETECT_OUTPUT_DIR = "C:\\Users\\ASUS\\Documents\\Iyo\\Kuliah\\Ekstensi S1\\Semester 4\\Hasil\\Prototype\\Output"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
VIDEO_EXT = (".mp4", ".avi", ".mov", ".mkv")

os.makedirs(DETECT_OUTPUT_DIR, exist_ok=True)


# =====================================================
# LOAD MODEL
# =====================================================
def load_model(model_path):
    if not os.path.exists(model_path):
        print(f"[ERROR] Model tidak ditemukan: {model_path}")
        return None
    print(f"Memuat model: {model_path} ...")
    model = YOLO(model_path)
    print(f"Model berhasil dimuat. Kelas: {list(model.names.values())}\n")
    return model


# =====================================================
# FITUR 1: DETEKSI VIA WEBCAM
# =====================================================
def detect_webcam(model, conf=0.25, imgsz=640, camera_index=0,
                   save_output=False, output_path=None):
    """
    Deteksi objek real-time langsung dari webcam.
    Tekan 'q' untuk keluar, tekan 's' untuk menyimpan screenshot frame saat ini.
    """
    # Gunakan backend DirectShow di Windows agar kamera USB eksternal
    # terdeteksi lebih stabil (hilangkan cv2.CAP_DSHOW jika di Linux/Mac)
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"[ERROR] Tidak bisa membuka webcam index {camera_index}")
        print("Jalankan 'python cek_kamera.py' untuk menemukan index kamera yang benar.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20

    writer = None
    if save_output:
        if output_path is None:
            output_path = os.path.join(DETECT_OUTPUT_DIR, "webcam_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print("\nWebcam aktif.")
    print("  [q] = keluar")
    print("  [s] = simpan screenshot frame saat ini\n")

    prev_time = time.time()
    screenshot_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal membaca frame dari webcam.")
            break

        results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
        annotated_frame = results[0].plot()

        curr_time = time.time()
        actual_fps = 1 / (curr_time - prev_time) if curr_time != prev_time else 0
        prev_time = curr_time

        cv2.putText(annotated_frame, f"FPS: {actual_fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        n_obj = len(results[0].boxes)
        cv2.putText(annotated_frame, f"Objek: {n_obj}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("YOLO Webcam Detection - [q] keluar, [s] screenshot", annotated_frame)

        if writer is not None:
            writer.write(annotated_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("Keluar dari webcam.")
            break
        elif key == ord('s'):
            screenshot_count += 1
            screenshot_path = os.path.join(
                DETECT_OUTPUT_DIR, f"webcam_screenshot_{screenshot_count}.jpg"
            )
            cv2.imwrite(screenshot_path, annotated_frame)
            print(f"Screenshot disimpan: {screenshot_path}")

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Video hasil deteksi disimpan di: {output_path}")
    cv2.destroyAllWindows()


def menu_webcam(model):
    print("\n--- DETEKSI VIA WEBCAM ---")
    camera_index = input("Index kamera (default 0, tekan Enter untuk pakai default): ").strip()
    camera_index = int(camera_index) if camera_index else 0

    save_choice = input("Simpan hasil rekaman ke video? (y/n): ").strip().lower()
    save_output = save_choice == "y"

    conf_input = input("Confidence threshold (default 0.25, tekan Enter untuk default): ").strip()
    conf = float(conf_input) if conf_input else 0.25

    detect_webcam(model, conf=conf, camera_index=camera_index, save_output=save_output)


# =====================================================
# FITUR 2: DETEKSI VIA FILE UPLOAD
# =====================================================
def pilih_file_dialog():
    """Membuka dialog pemilihan file (butuh GUI/tkinter)."""
    root = Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    filepath = filedialog.askopenfilename(
        title="Pilih gambar atau video",
        filetypes=[
            ("Media files", "*.jpg *.jpeg *.png *.bmp *.mp4 *.avi *.mov *.mkv"),
            ("All files", "*.*")
        ]
    )
    root.destroy()
    return filepath


def detect_from_file(model, filepath=None, conf=0.25, imgsz=640, show_result=True):
    """
    Deteksi objek dari file gambar atau video.
    Jika filepath=None, akan membuka dialog pemilihan file (butuh GUI/tkinter),
    atau meminta input path manual jika tkinter tidak tersedia.
    """
    if filepath is None:
        if TKINTER_AVAILABLE:
            print("Membuka dialog pemilihan file...")
            filepath = pilih_file_dialog()
        else:
            filepath = input("tkinter tidak tersedia. Masukkan path file secara manual: ").strip()

    if not filepath or not os.path.exists(filepath):
        print(f"[ERROR] File tidak ditemukan: {filepath}")
        return

    filename = os.path.basename(filepath)
    ext = os.path.splitext(filename)[1].lower()

    # ================= GAMBAR =================
    if ext in IMAGE_EXT:
        print(f"\n[GAMBAR] Mendeteksi: {filename}")
        results = model.predict(filepath, conf=conf, imgsz=imgsz, save=True,
                                 project=DETECT_OUTPUT_DIR, name="image_result", exist_ok=True)

        result_img = results[0].plot()
        result_img_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)

        boxes = results[0].boxes
        print(f"Jumlah objek terdeteksi: {len(boxes)}")
        for box in boxes:
            cls_name = model.names[int(box.cls)]
            conf_score = float(box.conf)
            print(f"  - {cls_name}: {conf_score:.2f}")

        if show_result:
            plt.figure(figsize=(10, 8))
            plt.imshow(result_img_rgb)
            plt.axis("off")
            plt.title(f"Hasil Deteksi: {filename}")
            plt.show()

        cv2.imshow(f"Hasil Deteksi: {filename} (tekan tombol apapun untuk tutup)", result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # ================= VIDEO =================
    elif ext in VIDEO_EXT:
        print(f"\n[VIDEO] Mendeteksi: {filename}")
        output_path = os.path.join(DETECT_OUTPUT_DIR, f"detected_{filename}")

        cap = cv2.VideoCapture(filepath)
        fps = cap.get(cv2.CAP_PROP_FPS) or 20
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        print("Memproses video... tekan 'q' pada jendela preview untuk berhenti lebih awal.")
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(frame, conf=conf, imgsz=imgsz, verbose=False)
            annotated_frame = results[0].plot()
            out.write(annotated_frame)

            cv2.imshow(f"Memproses: {filename} ([q] untuk stop)", annotated_frame)

            frame_idx += 1
            if frame_idx % 20 == 0:
                print(f"  Progress: {frame_idx}/{total_frames} frame")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Dihentikan oleh pengguna.")
                break

        cap.release()
        out.release()
        cv2.destroyAllWindows()
        print(f"Video hasil deteksi disimpan di: {output_path}")

    else:
        print(f"[SKIP] Format file tidak didukung: {filename}")


def menu_upload(model):
    print("\n--- DETEKSI VIA FILE UPLOAD ---")
    print("1. Pilih file lewat dialog (butuh GUI)")
    print("2. Ketik path file manual")
    pilihan = input("Pilih opsi (1/2): ").strip()

    conf_input = input("Confidence threshold (default 0.25, tekan Enter untuk default): ").strip()
    conf = float(conf_input) if conf_input else 0.25

    if pilihan == "1":
        detect_from_file(model, filepath=None, conf=conf)
    elif pilihan == "2":
        path = input("Masukkan path file (gambar/video): ").strip()
        detect_from_file(model, filepath=path, conf=conf)
    else:
        print("Pilihan tidak valid.")


# =====================================================
# FITUR 3: GANTI MODEL
# =====================================================
def menu_ganti_model():
    print("\n--- GANTI MODEL ---")
    new_path = input("Masukkan path model (.pt) baru: ").strip()
    model = load_model(new_path)
    return model


# =====================================================
# MENU UTAMA
# =====================================================
def main():
    print("=" * 60)
    print(" APLIKASI DETEKSI OBJEK YOLO ")
    print("=" * 60)

    model = load_model(DEFAULT_MODEL_PATH)
    if model is None:
        new_path = input("Masukkan path model (.pt) yang valid: ").strip()
        model = load_model(new_path)
        if model is None:
            print("Tidak bisa memuat model. Program berhenti.")
            return

    while True:
        print("\n" + "=" * 60)
        print(" MENU UTAMA")
        print("=" * 60)
        print("1. Deteksi via Webcam (real-time)")
        print("2. Deteksi via File Upload (gambar/video)")
        print("3. Ganti Model")
        print("4. Keluar")
        print("-" * 60)

        pilihan = input("Pilih menu (1-4): ").strip()

        if pilihan == "1":
            menu_webcam(model)
        elif pilihan == "2":
            menu_upload(model)
        elif pilihan == "3":
            new_model = menu_ganti_model()
            if new_model is not None:
                model = new_model
        elif pilihan == "4":
            print("Keluar dari aplikasi. Sampai jumpa!")
            break
        else:
            print("Pilihan tidak valid, coba lagi.")


if __name__ == "__main__":
    main()