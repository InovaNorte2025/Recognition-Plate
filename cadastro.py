import sys, time, re, sqlite3, cv2, os, tempfile
import numpy as np
from deepface import DeepFace
import easyocr
from PyQt6.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel, QPushButton,
    QHBoxLayout, QVBoxLayout, QMessageBox
)

# ============ CONFIGS ============
FACE_CAM_INDEX = 1
PLATE_CAM_INDEX = 2
OCR_LANGS = ['en']
OCR_MIN_PROB = 0.7
PLATE_MIN_LEN = 6
DB_PATH = "controle.db"
FACE_TIMEOUT_MS = 30000  # 30 s limite pra buscar rosto
RESET_DELAY_MS = 30000   # pausa após evento

ocr = easyocr.Reader(OCR_LANGS)

# ============ FUNÇÕES ============
def normalize_plate(text: str) -> str:
    t = re.sub(r'[^A-Z0-9]', '', text.upper())
    return t.replace('O', '0').replace('I', '1')

def preprocess_for_ocr(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 45, 45)
    return cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY,31,5)

def reconhecer_placa(frame):
    prep = preprocess_for_ocr(frame)
    resultados = ocr.readtext(prep)
    melhor, score = None, 0
    for (_, text, prob) in resultados:
        if not text: continue
        cand = normalize_plate(text)
        if prob >= OCR_MIN_PROB and len(cand) >= PLATE_MIN_LEN:
            s = prob * len(cand)
            if s > score:
                melhor, score = cand, s
    return melhor

def consultar_db_por_placa(placa):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT nome FROM autorizacoes
        WHERE placa=? AND date(validade)>=date('now')
    """,(placa,))
    rows = cur.fetchall()
    conn.close()
    return rows

def consultar_db_por_rosto():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        SELECT nome, rosto, placa FROM autorizacoes
        WHERE date(validade)>=date('now')
    """)
    rows = cur.fetchall()
    conn.close()
    return rows

# ============ THREADS ============
class VerifyFaceWorker(QThread):
    finished = pyqtSignal(bool, str)
    def __init__(self, frame):
        super().__init__()
        self.frame = frame
    def run(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
        cv2.imwrite(tmp.name, self.frame)
        verified, nome = False, ""
        try:
            for nome_ref, rosto_ref, _ in consultar_db_por_rosto():
                if not os.path.exists(rosto_ref): continue
                try:
                    result = DeepFace.verify(
                        img1_path=tmp.name, img2_path=rosto_ref,
                        model_name="SFace",
                        detector_backend="opencv",
                        enforce_detection=False
                    )
                    if result.get("distance") is not None and result["distance"] < 0.55:
                        verified, nome = True, nome_ref
                        break
                except: continue
        finally:
            for _ in range(5):
                try:
                    os.remove(tmp.name)
                    break
                except PermissionError:
                    time.sleep(0.2)
                except FileNotFoundError:
                    break
        self.finished.emit(verified, nome)

class VerifyPlateWorker(QThread):
    finished = pyqtSignal(bool, str, str)
    def __init__(self, placa):
        super().__init__()
        self.placa = placa
    def run(self):
        rows = consultar_db_por_placa(self.placa)
        autorizado = len(rows) > 0
        nome = rows[0][0] if autorizado else ""
        self.finished.emit(autorizado, nome, self.placa)

# ============ GUI PRINCIPAL ============
class AccessApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("C3S - AutoAccess (Face→Veículo + Reset + Timeout)")
        self.resize(1200, 650)

        # ---------- Câmeras ----------
        self.cap_face = cv2.VideoCapture(FACE_CAM_INDEX)
        self.cap_plate = cv2.VideoCapture(PLATE_CAM_INDEX)
        if not self.cap_face.isOpened() or not self.cap_plate.isOpened():
            QMessageBox.critical(self, "Erro", "Não foi possível abrir as câmeras.")
            sys.exit(1)

        # ---------- Layout ----------
        self.label_face, self.label_plate = QLabel(), QLabel()
        for l in (self.label_face, self.label_plate):
            l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            l.setMinimumSize(560, 420)
            l.setStyleSheet("background:#111; border:1px solid #333; color:#999;")

        # status
        self.status_label = QLabel("Aguardando rosto…")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.status_label.setStyleSheet("font-size:26px; color:#ddd; padding:10px;")

        # botão reset
        self.reset_btn = QPushButton("🔄 Reset")
        self.reset_btn.setFixedHeight(40)
        self.reset_btn.setStyleSheet("""
            QPushButton {
                font-size:18px;
                background-color:#0046cc;
                color:white;
                padding:6px 20px;
                border-radius:10px;
            }
            QPushButton:hover {
                background-color:#006aff;
            }
        """)
        self.reset_btn.clicked.connect(self.reiniciar_sistema)

        # layouts
        vids = QHBoxLayout()
        vids.addWidget(self.label_face)
        vids.addWidget(self.label_plate)

        main_layout = QVBoxLayout()
        main_layout.addLayout(vids)
        main_layout.addWidget(self.status_label)
        main_layout.addWidget(self.reset_btn, alignment=Qt.AlignmentFlag.AlignCenter)
        main_layout.setSpacing(12)
        main_layout.setContentsMargins(20, 10, 20, 15)

        wrapper = QWidget()
        wrapper.setLayout(main_layout)
        self.setCentralWidget(wrapper)

        # ---------- Timers ----------
        self.frame_timer = QTimer(self)
        self.frame_timer.timeout.connect(self.update_frames)
        self.frame_timer.start(30)

        self.logic_timer = QTimer(self)
        self.logic_timer.timeout.connect(self.run_logic)
        self.logic_timer.start(2000)  # 2 s entre tentativas

        # ---------- Estado ----------
        self.face_status = None
        self.plate_status = None
        self.await_vehicle = False
        self.face_name = ""
        self.latest_face_frame = None
        self.latest_plate_frame = None
        self.worker_face = None
        self.worker_plate = None
        self.sistema_pausado = False
        self.face_start_time = None

    # ---------- UI helpers ----------
    def set_status(self, msg, ok=None):
        color = "#28a745" if ok is True else "#dc3545" if ok is False else "#cccccc"
        prefix = "✅ " if ok is True else "⛔ " if ok is False else ""
        self.status_label.setStyleSheet(f"font-size:26px; color:{color}; padding:10px;")
        self.status_label.setText(f"{prefix}{msg}")

    def update_frames(self):
        if self.sistema_pausado: return
        ok1, f1 = self.cap_face.read()
        ok2, f2 = self.cap_plate.read()
        if not (ok1 and ok2): return
        self.latest_face_frame, self.latest_plate_frame = f1, f2

        face_color = (255,255,255)
        if self.face_status == "processando": face_color = (0,150,255)
        elif self.face_status is True: face_color = (0,255,0)
        elif self.face_status is False: face_color = (0,0,255)
        plate_color = (255,255,255)
        if self.plate_status == "processando": plate_color = (0,150,255)
        elif self.plate_status is True: plate_color = (0,255,0)
        elif self.plate_status is False: plate_color = (0,0,255)

        f1b = cv2.copyMakeBorder(f1,10,10,10,10,cv2.BORDER_CONSTANT,value=face_color)
        f2b = cv2.copyMakeBorder(f2,10,10,10,10,cv2.BORDER_CONSTANT,value=plate_color)
        self.label_face.setPixmap(self.to_pixmap(f1b,self.label_face))
        self.label_plate.setPixmap(self.to_pixmap(f2b,self.label_plate))

    def to_pixmap(self, frame, target):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h,w,ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch*w, QImage.Format.Format_RGB888)
        return QPixmap.fromImage(qimg).scaled(target.width(), target.height(),
                Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)

    # ---------- Lógica ----------
    def run_logic(self):
        if self.sistema_pausado or self.await_vehicle: return
        if self.latest_face_frame is None: return

        # inicia busca de rosto
        if self.face_start_time is None:
            self.face_start_time = time.time()
            self.set_status("Procurando rosto cadastrado...", ok=None)

        elapsed = time.time() - self.face_start_time
        if elapsed <= 30:
            self.set_status(f"Analisando rosto... ({int(elapsed)} s)", ok=None)
            if not self.worker_face or not self.worker_face.isRunning():
                self.face_status = "processando"
                self.worker_face = VerifyFaceWorker(self.latest_face_frame.copy())
                self.worker_face.finished.connect(self.on_face_verified)
                self.worker_face.start()
        else:
            # tempo esgotado
            self.set_status("Tempo esgotado — aguardando veículo", ok=None)
            self.await_vehicle = True

        # se já esperando veículo, tenta ler placa
        if self.await_vehicle and not self.worker_plate:
            placa = reconhecer_placa(self.latest_plate_frame)
            if placa:
                self.plate_status = "processando"
                self.set_status(f"Lendo placa {placa}...", ok=None)
                self.worker_plate = VerifyPlateWorker(placa)
                self.worker_plate.finished.connect(self.on_plate_verified)
                self.worker_plate.start()

    def on_face_verified(self, autorizado, nome):
        if autorizado:
            self.face_status = True
            self.face_name = nome
            self.set_status(f"✅ Rosto reconhecido ({nome}). Aguardando veículo...", ok=True)
            self.await_vehicle = True
        else:
            self.face_status = None  # continua tentando
        self.logic_timer.start(2000)

    def on_plate_verified(self, autorizado, nome, placa):
        self.plate_status = autorizado
        if autorizado:
            self.set_status(f"✅ Veículo {placa} autorizado", ok=True)
            self.pausar_sistema("Aprovado", self.face_name or nome, placa)
        else:
            self.set_status(f"⛔ Placa {placa} não autorizada", ok=False)
            self.pausar_sistema("Negado", self.face_name or nome, placa)

    # ---------- Registro / Pausa / Reset ----------
    def salvar_evento(self, nome, placa, resultado):
        os.makedirs("logs_acesso", exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        rosto_path = f"logs_acesso/rosto_{ts}.jpg"
        placa_path = f"logs_acesso/placa_{ts}.jpg"
        if self.latest_face_frame is not None: cv2.imwrite(rosto_path,self.latest_face_frame)
        if self.latest_plate_frame is not None: cv2.imwrite(placa_path,self.latest_plate_frame)
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute("""CREATE TABLE IF NOT EXISTS registros_acesso(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            nome TEXT, placa TEXT, resultado TEXT,
            caminho_rosto TEXT, caminho_placa TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)""")
        cur.execute("INSERT INTO registros_acesso(nome,placa,resultado,caminho_rosto,caminho_placa) VALUES(?,?,?,?,?)",
                    (nome,placa,resultado,rosto_path,placa_path))
        conn.commit(); conn.close()

    def pausar_sistema(self, resultado, nome, placa):
        if self.sistema_pausado: return
        self.sistema_pausado = True
        self.frame_timer.stop()
        self.salvar_evento(nome, placa, resultado)
        self.set_status(f"{resultado}! Aguardando próximo veículo...", ok=(resultado=="Aprovado"))
        QTimer.singleShot(RESET_DELAY_MS, self.reiniciar_sistema)

    def reiniciar_sistema(self):
        self.face_status = None
        self.plate_status = None
        self.await_vehicle = False
        self.face_name = ""
        self.face_start_time = None
        self.sistema_pausado = False
        self.worker_face = None
        self.worker_plate = None
        self.set_status("Aguardando rosto…", ok=None)
        self.frame_timer.start(30)
        self.logic_timer.start(2000)

    def closeEvent(self, e):
        self.frame_timer.stop(); self.logic_timer.stop()
        if self.cap_face: self.cap_face.release()
        if self.cap_plate: self.cap_plate.release()
        super().closeEvent(e)

# ============ MAIN ============
if __name__=="__main__":
    app = QApplication(sys.argv)
    win = AccessApp()
    win.show()
    sys.exit(app.exec())
