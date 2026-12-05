import threading
import time
import av
import cv2
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(
    page_title="Monitoreo Centro de Contacto - YOLO",
    page_icon="🚨",
    layout="wide",
)

# Estilos suaves para una interfaz más limpia y amigable
st.markdown(
    """
    <style>
        .block-container {padding-top: 1.4rem; padding-bottom: 1.5rem;}
        .alert-card {
            padding: 0.85rem 1rem;
            border-radius: 0.6rem;
            margin-bottom: 0.6rem;
            border-left: 5px solid;
        }
        .alert-phone {
            background-color: rgba(220, 38, 38, 0.12);
            border-color: #dc2626;
        }
        .alert-cap {
            background-color: rgba(217, 119, 6, 0.14);
            border-color: #d97706;
        }
        .alert-ok {
            background-color: rgba(22, 163, 74, 0.12);
            border-color: #16a34a;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Identificación de Objetos: Persona, Celular y Gorras")
st.caption("Integrantes: Mayra Castañeda · Julián Marín · Andrés Torres")
st.markdown(
    "Monitoreo en tiempo real para centro de contacto: genera alertas cuando el *bounding box* de un **celular** "
    "o de una **gorra** se intersecta o se ubica sobre el *bounding box* de una **persona**."
)

# --- Barra lateral de configuración ---
st.sidebar.header("Configuración del Modelo y Reglas")
model_path = st.sidebar.text_input("Ruta o nombre del modelo (.pt)", value="best.pt")
conf_threshold = st.sidebar.slider("Umbral de confianza (conf)", 0.10, 0.95, 0.40, 0.05)
img_size = st.sidebar.selectbox("Tamaño de inferencia (imgsz)", [320, 480, 512, 640], index=2)

min_phone_overlap_pct = st.sidebar.slider(
    "Solapamiento mínimo celular - persona (%)",
    min_value=0,
    max_value=80,
    value=5,
    step=5,
    help="Porcentaje del área del celular que debe intersectar con la persona.",
)

min_cap_overlap_pct = st.sidebar.slider(
    "Solapamiento mínimo gorra - persona (%)",
    min_value=0,
    max_value=80,
    value=10,
    step=5,
    help="Porcentaje del área de la gorra que debe intersectar con la persona.",
)

reset_clicked = st.sidebar.button("Reiniciar contadores de alertas", use_container_width=True)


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
CAP_KEYWORDS = ("cap", "gorra", "gorras", "hat", "beanie")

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

with st.sidebar.expander("Clases detectadas en el modelo", expanded=False):
    st.write(f"**Personas:** {[class_names[i] for i in person_ids] or 'No mapeada'}")
    st.write(f"**Celulares:** {[class_names[i] for i in phone_ids] or 'No mapeada'}")
    st.write(f"**Gorras:** {[class_names[i] for i in cap_ids] or 'No mapeada'}")


def box_area(box):
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def box_center(box):
    return ((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5)


def intersection_box(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x2 <= x1 or y2 <= y1:
        return None
    return [x1, y1, x2, y2]


def check_intersection(person_box, item_box, min_item_overlap_frac: float):
    inter = intersection_box(person_box, item_box)
    if inter is None:
        return False, None, 0.0

    item_area = box_area(item_box)
    if item_area <= 0:
        return False, None, 0.0

    inter_area = box_area(inter)
    overlap_frac = inter_area / item_area
    matched = overlap_frac >= min_item_overlap_frac
    return matched, inter, overlap_frac * 100.0


def build_event_signature(kind: str, person_box, item_box) -> tuple:
    """Genera una firma aproximada para distinguir alertas distintas y evitar contar el mismo cuadro repetido."""
    pcx, pcy = box_center(person_box)
    icx, icy = box_center(item_box)
    # Cuantizamos centros en celdas de ~40 px para detectar si es un evento/posición distinta o una nueva persona/objeto
    return (
        kind,
        round(pcx / 40.0),
        round(pcy / 40.0),
        round(icx / 40.0),
        round(icy / 40.0),
    )


class YOLOAlertProcessor(VideoProcessorBase):
    def __init__(
        self,
        yolo_model,
        conf: float,
        imgsz: int,
        p_ids,
        ph_ids,
        c_ids,
        f_ids,
        min_phone_frac: float,
        min_cap_frac: float,
    ):
        self.model = yolo_model
        self.conf = conf
        self.imgsz = imgsz
        self.person_ids = set(p_ids)
        self.phone_ids = set(ph_ids)
        self.cap_ids = set(c_ids)
        self.filter_ids = f_ids if f_ids else None
        self.min_phone_frac = min_phone_frac
        self.min_cap_frac = min_cap_frac

        self._lock = threading.Lock()
        self.active_phone_alerts = []
        self.active_cap_alerts = []
        self.counts = {"persona": 0, "celular": 0, "gorra": 0}

        # Contadores acumulados de alertas distintas
        self.distinct_phone_alerts = 0
        self.distinct_cap_alerts = 0
        self.distinct_total_alerts = 0
        self._prev_active_signatures = set()
        self.alert_history = []  # lista de dicts: hora, tipo, detalle

    def reset_counters(self):
        with self._lock:
            self.distinct_phone_alerts = 0
            self.distinct_cap_alerts = 0
            self.distinct_total_alerts = 0
            self._prev_active_signatures = set()
            self.alert_history = []

    def get_state(self):
        with self._lock:
            return {
                "phone_alerts": list(self.active_phone_alerts),
                "cap_alerts": list(self.active_cap_alerts),
                "counts": dict(self.counts),
                "distinct_phone": self.distinct_phone_alerts,
                "distinct_cap": self.distinct_cap_alerts,
                "distinct_total": self.distinct_total_alerts,
                "history": list(self.alert_history[-8:]),
            }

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
                box_list = box.tolist()
                if cid in self.person_ids:
                    person_boxes.append(box_list)
                if cid in self.phone_ids:
                    phone_boxes.append(box_list)
                if cid in self.cap_ids:
                    cap_boxes.append(box_list)

        current_phone_msgs = []
        current_cap_msgs = []
        current_signatures = set()
        new_events_to_log = []

        # 1. Intersección Persona - Celular
        for p_idx, p_box in enumerate(person_boxes, start=1):
            for ph_idx, ph_box in enumerate(phone_boxes, start=1):
                matched, inter, ov_pct = check_intersection(p_box, ph_box, self.min_phone_frac)
                if matched:
                    sig = build_event_signature("celular", p_box, ph_box)
                    current_signatures.add(sig)
                    msg = f"Persona #{p_idx} usando celular #{ph_idx} (solap. {ov_pct:.0f}%)"
                    current_phone_msgs.append(msg)

                    if sig not in self._prev_active_signatures:
                        new_events_to_log.append(("celular", msg))

                    if inter is not None:
                        ix1, iy1, ix2, iy2 = map(int, inter)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (0, 0, 255), 3)
                    x1, y1, x2, y2 = map(int, ph_box)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(
                        annotated,
                        f"ALERTA CELULAR ({ov_pct:.0f}%)",
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2,
                    )

        # 2. Intersección Persona - Gorra
        for p_idx, p_box in enumerate(person_boxes, start=1):
            for c_idx, c_box in enumerate(cap_boxes, start=1):
                matched, inter, ov_pct = check_intersection(p_box, c_box, self.min_cap_frac)
                if matched:
                    sig = build_event_signature("gorra", p_box, c_box)
                    current_signatures.add(sig)
                    msg = f"Persona #{p_idx} lleva gorra #{c_idx} (solap. {ov_pct:.0f}%)"
                    current_cap_msgs.append(msg)

                    if sig not in self._prev_active_signatures:
                        new_events_to_log.append(("gorra", msg))

                    if inter is not None:
                        ix1, iy1, ix2, iy2 = map(int, inter)
                        cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), (0, 165, 255), 3)
                    x1, y1, x2, y2 = map(int, c_box)
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 165, 255), 2)
                    cv2.putText(
                        annotated,
                        f"ALERTA GORRA ({ov_pct:.0f}%)",
                        (x1, max(22, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 140, 255),
                        2,
                    )

        # Banner superior en el video si hay alguna alerta activa
        banner_lines = []
        if current_phone_msgs:
            banner_lines.append(f"ALERTA: CELULAR EN PERSONA ({len(current_phone_msgs)})")
        if current_cap_msgs:
            banner_lines.append(f"ALERTA: PERSONA CON GORRA ({len(current_cap_msgs)})")

        if banner_lines:
            banner_h = 34 * len(banner_lines) + 12
            bg_color = (0, 0, 210) if current_phone_msgs else (0, 130, 230)
            cv2.rectangle(annotated, (10, 10), (650, 10 + banner_h), bg_color, -1)
            for idx, line in enumerate(banner_lines):
                y_pos = 34 + idx * 32
                cv2.putText(
                    annotated,
                    line,
                    (20, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        now_str = time.strftime("%H:%M:%S")
        with self._lock:
            self.active_phone_alerts = current_phone_msgs
            self.active_cap_alerts = current_cap_msgs
            self.counts = {
                "persona": len(person_boxes),
                "celular": len(phone_boxes),
                "gorra": len(cap_boxes),
            }
            for kind, detail in new_events_to_log:
                self.distinct_total_alerts += 1
                if kind == "celular":
                    self.distinct_phone_alerts += 1
                elif kind == "gorra":
                    self.distinct_cap_alerts += 1
                self.alert_history.append({"hora": now_str, "tipo": kind, "detalle": detail})

            # Se conservan firmas activas; al desaparecer o cambiar de posición/tipo, podrá contarse una nueva alerta distinta
            self._prev_active_signatures = current_signatures

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


col_video, col_panel = st.columns([2.2, 1.1], gap="large")

with col_video:
    st.subheader("Cámara en Tiempo Real")
    rtc_configuration = RTCConfiguration(
        {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
    )

    ctx = webrtc_streamer(
        key="yolo-person-phone-cap-alert",
        rtc_configuration=rtc_configuration,
        video_processor_factory=lambda: YOLOAlertProcessor(
            yolo_model=model,
            conf=conf_threshold,
            imgsz=img_size,
            p_ids=person_ids,
            ph_ids=phone_ids,
            c_ids=cap_ids,
            f_ids=target_ids if target_ids else None,
            min_phone_frac=min_phone_overlap_pct / 100.0,
            min_cap_frac=min_cap_overlap_pct / 100.0,
        ),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

    if reset_clicked and ctx.video_processor:
        ctx.video_processor.reset_counters()

with col_panel:
    st.subheader("Panel de Alertas y Conteo")
    k1, k2, k3 = st.columns(3)
    m_total = k1.empty()
    m_phone = k2.empty()
    m_cap = k3.empty()

    st.markdown("**Estado actual en cámara**")
    alerts_box = st.empty()

    st.markdown("**Detecciones en el cuadro actual**")
    detections_box = st.empty()

    st.markdown("**Historial reciente de alertas distintas**")
    history_box = st.empty()


def render_dashboard(state: dict):
    m_total.metric("Alertas distintas", state["distinct_total"])
    m_phone.metric("Celular", state["distinct_phone"])
    m_cap.metric("Gorra", state["distinct_cap"])

    phone_list = state["phone_alerts"]
    cap_list = state["cap_alerts"]

    if not phone_list and not cap_list:
        alerts_box.markdown(
            '<div class="alert-card alert-ok">✅ <b>Sin alertas activas:</b> no hay intersección de celular o gorra con persona.</div>',
            unsafe_allow_html=True,
        )
    else:
        html_cards = []
        for item in phone_list:
            html_cards.append(
                f'<div class="alert-card alert-phone">🚨 <b>Alerta de Celular:</b> {item}</div>'
            )
        for item in cap_list:
            html_cards.append(
                f'<div class="alert-card alert-cap">🧢 <b>Alerta de Gorra:</b> {item}</div>'
            )
        alerts_box.markdown("".join(html_cards), unsafe_allow_html=True)

    c = state["counts"]
    detections_box.markdown(
        f"- **Personas:** {c['persona']}  
"
        f"- **Celulares:** {c['celular']}  
"
        f"- **Gorras:** {c['gorra']}"
    )

    hist = state["history"]
    if hist:
        lines = []
        for ev in reversed(hist):
            icon = "🚨" if ev["tipo"] == "celular" else "🧢"
            lines.append(f"- `{ev['hora']}` {icon} {ev['detalle']}")
        history_box.markdown("
".join(lines))
    else:
        history_box.caption("Aún no se han registrado alertas distintas.")


if ctx.state.playing and ctx.video_processor:
    while ctx.state.playing:
        current_state = ctx.video_processor.get_state()
        render_dashboard(current_state)
        time.sleep(0.3)
else:
    render_dashboard(
        {
            "phone_alerts": [],
            "cap_alerts": [],
            "counts": {"persona": 0, "celular": 0, "gorra": 0},
            "distinct_phone": 0,
            "distinct_cap": 0,
            "distinct_total": 0,
            "history": [],
        }
    )
    st.info("Haz clic en **START** para iniciar la cámara y monitorear las alertas en tiempo real.")
