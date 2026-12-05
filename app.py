import threading
import time
import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="Proyecto Aprendizaje Automático", page_icon="📷", layout="wide")
st.caption("Integrantes: Mayra Castañeda - Andrés Tafurt - Julián Marin")

st.title("Identificación de Objetos: Persona, Celular y Gorras")
st.caption("El proyecto genera una alerta 🚨 cuando el bounding box de un celular o una gorra se intersecta o se ubica dentro del bounding box de una persona.")

# Contadores acumulados persistentes (solo se reinician con el botón de reinicio)
if "cum_phone_events" not in st.session_state:
    st.session_state.cum_phone_events = 0
if "cum_cap_events" not in st.session_state:
    st.session_state.cum_cap_events = 0
if "seen_phone_events" not in st.session_state:
    st.session_state.seen_phone_events = 0
if "seen_cap_events" not in st.session_state:
    st.session_state.seen_cap_events = 0
if "persistent_phone_events" not in st.session_state:
    st.session_state.persistent_phone_events = 0
if "persistent_cap_events" not in st.session_state:
    st.session_state.persistent_cap_events = 0
if "persistent_last_signature" not in st.session_state:
    st.session_state.persistent_last_signature = None
if "persistent_history" not in st.session_state:
    st.session_state.persistent_history = []
if "persistent_last_alert_ts" not in st.session_state:
    st.session_state.persistent_last_alert_ts = 0.0

# Sidebar de configuración
st.sidebar.header("Configuración del Modelo")
model_path = st.sidebar.text_input("Ruta o nombre del modelo (.pt)", value="best.pt")
conf_threshold = st.sidebar.slider("Umbral de confianza (conf)", 0.10, 0.95, 0.40, 0.05)
img_size = st.sidebar.selectbox("Tamaño de inferencia (imgsz)", [320, 480, 640], index=1)

min_overlap_ratio = st.sidebar.slider(
    "Solapamiento mínimo del celular (%)",
    min_value=0,
    max_value=80,
    value=5,
    step=5,
    help="Porcentaje del área del celular que debe intersectar con la persona (0% = cualquier intersección).",
)

min_cap_overlap_ratio = st.sidebar.slider(
    "Solapamiento mínimo de la gorra (%)",
    min_value=0,
    max_value=80,
    value=5,
    step=5,
    help="Porcentaje del área de la gorra que debe intersectar con la persona (0% = cualquier intersección).",
)

camera_max_height = st.sidebar.slider(
    "Altura máxima de cámara en pantalla (px)",
    min_value=260,
    max_value=620,
    value=420,
    step=20,
    help="Ajusta el alto visual de la cámara para que quepa completa en pantalla sin hacer scroll.",
)


@st.cache_resource
def load_model(path: str):
    return YOLO(path)


try:
    model = load_model(model_path)
    st.sidebar.success(f"Modelo cargado: {model_path}")
except Exception as e:
    st.error(f"No se pudo cargar el modelo '{model_path}'. Verifica que el archivo exista en el repositorio.")
    st.exception(e)
    st.stop()

class_names = model.names  # dict {id: nombre}

PERSON_KEYWORDS = ("person", "persona", "humano")
PHONE_KEYWORDS = ("cell phone", "phone", "celular", "mobile", "telefono", "teléfono")
CAP_KEYWORDS = ("cap", "hat", "gorra", "gorras")

person_ids = [
    cid for cid, name in class_names.items()
    if any(k in str(name).strip().lower() for k in PERSON_KEYWORDS)
]
phone_ids = [
    cid for cid, name in class_names.items()
    if any(k in str(name).strip().lower() for k in PHONE_KEYWORDS)
]
cap_ids = [
    cid for cid, name in class_names.items()
    if any(k in str(name).strip().lower() for k in CAP_KEYWORDS)
]
target_ids = list(set(person_ids + phone_ids + cap_ids))


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def intersection_box(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def check_intersection(person_box, phone_box, min_phone_overlap_frac: float):
    inter = intersection_box(person_box, phone_box)
    if inter is None:
        return False, None

    phone_area = box_area(phone_box)
    if phone_area <= 0:
        return False, None

    inter_area = box_area(inter)
    phone_overlap_frac = inter_area / phone_area
    matched = phone_overlap_frac >= min_phone_overlap_frac
    return matched, inter


class YOLOAlertProcessor(VideoProcessorBase):
    def __init__(
        self,
        yolo_model,
        conf: float,
        imgsz: int,
        p_ids,
        ph_ids,
        f_ids,
        min_frac: float,
        c_ids=None,
        min_cap_frac: float = 0.05,
        init_phone_events: int = 0,
        init_cap_events: int = 0,
        init_signature=None,
        init_history=None,
        init_last_ts: float = 0.0,
    ):
        self.model = yolo_model
        self.conf = conf
        self.imgsz = imgsz
        self.person_ids = set(p_ids)
        self.phone_ids = set(ph_ids)
        self.cap_ids = set(c_ids) if c_ids else set()
        self.filter_ids = f_ids if f_ids else None
        self.min_frac = min_frac
        self.min_cap_frac = min_cap_frac

        self._lock = threading.Lock()
        self.alert_active = False
        self.alert_count = 0
        self.last_alert_ts = init_last_ts

        # Estado adicional para gorras y conteo persistente de cambios de alerta
        self.cap_alert_active = False
        self.cap_matches_count = 0
        self.phone_events_total = init_phone_events
        self.cap_events_total = init_cap_events
        self.last_signature = init_signature
        self.alert_history = list(init_history) if init_history else []

    def get_alert_state(self):
        with self._lock:
            return self.alert_active, self.alert_count, self.last_alert_ts

    def get_extended_state(self):
        with self._lock:
            return {
                "phone_active": self.alert_active,
                "phone_matches": self.alert_count,
                "cap_active": self.cap_alert_active,
                "cap_matches": self.cap_matches_count,
                "phone_events_total": self.phone_events_total,
                "cap_events_total": self.cap_events_total,
                "last_signature": self.last_signature,
                "last_alert_ts": self.last_alert_ts,
                "history": list(self.alert_history),
            }

    def reset_counters(self):
        with self._lock:
            self.phone_events_total = 0
            self.cap_events_total = 0
            self.last_signature = None
            self.alert_history = []
            self.last_alert_ts = 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")

        results = self.model.predict(
            source=img,
            conf=self.conf,
            imgsz=self.imgsz,
            classes=self.filter_ids,
            verbose=False,
        )

        res = results[0]
        annotated = res.plot()

        person_boxes = []
        phone_boxes = []
        cap_boxes = []

        if res.boxes is not None and len(res.boxes) > 0:
            xyxy_list = res.boxes.xyxy.cpu().numpy()
            cls_list = res.boxes.cls.cpu().numpy().astype(int)

            for box, cid in zip(xyxy_list, cls_list):
                if cid in self.person_ids:
                    person_boxes.append(box.tolist())
                if cid in self.phone_ids:
                    phone_boxes.append(box.tolist())
                if cid in self.cap_ids:
                    cap_boxes.append(box.tolist())

        pairs_matched = 0
        for p_box in person_boxes:
            for ph_box in phone_boxes:
                matched, inter = check_intersection(p_box, ph_box, self.min_frac)
                if matched:
                    pairs_matched += 1
                    if inter is not None:
                        x1, y1, x2, y2 = map(int, inter)
                        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 3)
                    px1, py1, px2, py2 = map(int, ph_box)
                    cv2.rectangle(annotated, (px1, py1), (px2, py2), (0, 0, 255), 2)

        cap_pairs_matched = 0
        for p_box in person_boxes:
            for c_box in cap_boxes:
                cap_matched, cap_inter = check_intersection(p_box, c_box, self.min_cap_frac)
                if cap_matched:
                    cap_pairs_matched += 1
                    if cap_inter is not None:
                        cx1, cy1, cx2, cy2 = map(int, cap_inter)
                        cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (0, 165, 255), 2)
                    bx1, by1, bx2, by2 = map(int, c_box)
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (0, 165, 255), 2)

        is_alert = pairs_matched > 0
        is_cap_alert = cap_pairs_matched > 0
        now = time.time()

        # Firma de alerta: solo incrementa cuando el estado de alerta cambia a un escenario distinto
        current_signature = (
            ("celular", pairs_matched) if is_alert else None,
            ("gorra", cap_pairs_matched) if is_cap_alert else None,
        )

        with self._lock:
            self.alert_active = is_alert
            self.alert_count = pairs_matched
            self.cap_alert_active = is_cap_alert
            self.cap_matches_count = cap_pairs_matched

            if current_signature != self.last_signature:
                hora_str = time.strftime("%H:%M:%S", time.localtime(now))
                if is_alert and (self.last_signature is None or self.last_signature[0] != ("celular", pairs_matched)):
                    self.phone_events_total += 1
                    self.alert_history.append(
                        f"[{hora_str}] 📱 Alerta Celular #{self.phone_events_total} ({pairs_matched} coincidencia/s)"
                    )
                if is_cap_alert and (self.last_signature is None or self.last_signature[1] != ("gorra", cap_pairs_matched)):
                    self.cap_events_total += 1
                    self.alert_history.append(
                        f"[{hora_str}] 🧢 Alerta Gorra #{self.cap_events_total} ({cap_pairs_matched} coincidencia/s)"
                    )
                self.last_signature = current_signature

            if is_alert or is_cap_alert:
                self.last_alert_ts = now

        banner_y = 10
        if is_alert:
            banner_text = f"ALERTA: CELULAR EN PERSONA ({pairs_matched} coincidencia/s)"
            cv2.rectangle(annotated, (10, banner_y), (620, banner_y + 42), (0, 0, 220), -1)
            cv2.putText(
                annotated,
                banner_text,
                (20, banner_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            banner_y += 50

        if is_cap_alert:
            cap_banner_text = f"ALERTA: PERSONA CON GORRA ({cap_pairs_matched} coincidencia/s)"
            cv2.rectangle(annotated, (10, banner_y), (620, banner_y + 42), (0, 140, 255), -1)
            cv2.putText(
                annotated,
                cap_banner_text,
                (20, banner_y + 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


def sync_cumulative_counters(ext: dict):
    """Suma únicamente los incrementos nuevos al contador acumulado sin borrar valores previos."""
    proc_phone = int(ext.get("phone_events_total", 0))
    proc_cap = int(ext.get("cap_events_total", 0))

    if proc_phone < st.session_state.seen_phone_events:
        # El procesador fue recreado: re-anclar punto de referencia sin perder lo acumulado
        st.session_state.seen_phone_events = proc_phone
    else:
        delta_phone = proc_phone - st.session_state.seen_phone_events
        if delta_phone > 0:
            st.session_state.cum_phone_events += delta_phone
            st.session_state.seen_phone_events = proc_phone

    if proc_cap < st.session_state.seen_cap_events:
        st.session_state.seen_cap_events = proc_cap
    else:
        delta_cap = proc_cap - st.session_state.seen_cap_events
        if delta_cap > 0:
            st.session_state.cum_cap_events += delta_cap
            st.session_state.seen_cap_events = proc_cap

    st.session_state.persistent_phone_events = st.session_state.cum_phone_events
    st.session_state.persistent_cap_events = st.session_state.cum_cap_events

    if ext.get("last_signature") is not None:
        st.session_state.persistent_last_signature = ext["last_signature"]
    if ext.get("last_alert_ts", 0.0) > st.session_state.persistent_last_alert_ts:
        st.session_state.persistent_last_alert_ts = ext["last_alert_ts"]

    # Fusionar historial nuevo sin perder registros anteriores
    existing_set = set(st.session_state.persistent_history)
    for entry in ext.get("history", []):
        if entry not in existing_set:
            st.session_state.persistent_history.append(entry)
            existing_set.add(entry)


# Estilo para que la cámara quepa en pantalla sin desbordarse
st.markdown(
    f"""
    <style>
        div[data-testid="stwebrtc"] video {{
            max-height: {camera_max_height}px;
            width: 100%;
            object-fit: contain;
            border-radius: 10px;
            background-color: #111827;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.divider()
    st.subheader("Control de Alertas")
    reset_clicked = st.button("Reiniciar contadores de alertas", use_container_width=True)

rtc_configuration = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)

init_phone_ev = st.session_state.cum_phone_events
init_cap_ev = st.session_state.cum_cap_events
init_sig = st.session_state.persistent_last_signature
init_hist = st.session_state.persistent_history
init_ts = st.session_state.persistent_last_alert_ts

# Panel principal: contadores a la izquierda y cámara compacta a la derecha
left_panel, right_panel = st.columns([1.2, 2.3], gap="medium")

with left_panel:
    st.subheader("📊 Contadores de Alertas")
    alert_placeholder = st.empty()
    metrics_placeholder = st.empty()
    history_placeholder = st.empty()

with right_panel:
    st.subheader("🎥 Cámara en Tiempo Real")
    ctx = webrtc_streamer(
        key="yolo-person-phone-alert",
        rtc_configuration=rtc_configuration,
        video_processor_factory=lambda: YOLOAlertProcessor(
            yolo_model=model,
            conf=conf_threshold,
            imgsz=img_size,
            p_ids=person_ids,
            ph_ids=phone_ids,
            f_ids=target_ids if target_ids else None,
            min_frac=min_overlap_ratio / 100.0,
            c_ids=cap_ids,
            min_cap_frac=min_cap_overlap_ratio / 100.0,
            init_phone_events=init_phone_ev,
            init_cap_events=init_cap_ev,
            init_signature=init_sig,
            init_history=init_hist,
            init_last_ts=init_ts,
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

if reset_clicked:
    st.session_state.cum_phone_events = 0
    st.session_state.cum_cap_events = 0
    st.session_state.seen_phone_events = 0
    st.session_state.seen_cap_events = 0
    st.session_state.persistent_phone_events = 0
    st.session_state.persistent_cap_events = 0
    st.session_state.persistent_last_signature = None
    st.session_state.persistent_history = []
    st.session_state.persistent_last_alert_ts = 0.0
    if ctx.video_processor and hasattr(ctx.video_processor, "reset_counters"):
        ctx.video_processor.reset_counters()


def render_left_dashboard(active: bool, count: int, ext: dict):
    sync_cumulative_counters(ext)

    mensajes = []
    if active:
        mensajes.append(
            f"🚨 **ALERTA CELULAR:** Celular interceptando persona ({count} coincidencia(s))."
        )
    if ext["cap_active"]:
        mensajes.append(
            f"🧢 **ALERTA GORRA:** Persona con gorra detectada ({ext['cap_matches']} coincidencia(s))."
        )

    if mensajes:
        alert_placeholder.error("  |  ".join(mensajes))
    else:
        alert_placeholder.success("✅ Sin alertas activas.")

    with metrics_placeholder.container():
        row1_a, row1_b = st.columns(2)
        row1_a.metric("Eventos Alerta Celular", st.session_state.cum_phone_events)
        row1_b.metric("Eventos Alerta Gorra", st.session_state.cum_cap_events)
        row2_a, row2_b = st.columns(2)
        row2_a.metric("Celulares en Persona (actual)", count)
        row2_b.metric("Gorras en Persona (actual)", ext["cap_matches"])

    with history_placeholder.container():
        recent_items = list(reversed(st.session_state.persistent_history[-8:]))
        if recent_items:
            with st.expander("📋 Últimos cambios de alerta", expanded=True):
                for item in recent_items:
                    st.write(item)
        else:
            st.caption("Aún no se registran cambios de alerta.")


if ctx.state.playing and ctx.video_processor:
    while ctx.state.playing:
        active, count, last_ts = ctx.video_processor.get_alert_state()
        ext = (
            ctx.video_processor.get_extended_state()
            if hasattr(ctx.video_processor, "get_extended_state")
            else {
                "phone_active": active,
                "phone_matches": count,
                "cap_active": False,
                "cap_matches": 0,
                "phone_events_total": st.session_state.cum_phone_events,
                "cap_events_total": st.session_state.cum_cap_events,
                "last_signature": st.session_state.persistent_last_signature,
                "last_alert_ts": st.session_state.persistent_last_alert_ts,
                "history": st.session_state.persistent_history,
            }
        )

        render_left_dashboard(active, count, ext)
        time.sleep(0.3)
else:
    if not reset_clicked:
        st.info("Haz clic en **START** en el panel de cámara para iniciar o continuar el monitoreo.")
    render_left_dashboard(
        active=False,
        count=0,
        ext={
            "phone_active": False,
            "phone_matches": 0,
            "cap_active": False,
            "cap_matches": 0,
            "phone_events_total": st.session_state.cum_phone_events,
            "cap_events_total": st.session_state.cum_cap_events,
            "last_signature": st.session_state.persistent_last_signature,
            "last_alert_ts": st.session_state.persistent_last_alert_ts,
            "history": st.session_state.persistent_history,
        },
    )
