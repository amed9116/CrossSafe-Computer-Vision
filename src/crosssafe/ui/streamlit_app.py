"""CrossSafe — Enterprise Interactive Surveillance Dashboard."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import pandas as pd
import plotly.express as px

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from crosssafe.config import load_yaml, resolve_camera_config_path
from crosssafe.geometry.calibration import CalibrationInfo, is_ttc_enabled
from crosssafe.geometry.roi import CrosswalkGeometry
from crosssafe.storage.repository import EventRecord, EventRepository


def load_live_state(outputs_dir: Path) -> dict[str, Any] | None:
    """Load the latest live pipeline snapshot if available."""
    state_path = outputs_dir / "live_state.json"
    if not state_path.exists():
        return None
    try:
        return json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def translate_factor_fr(raw: str, group: bool = False) -> str:
    """Translate technical risk factor codes into clear French labels."""
    exact_map = {
        "co_presence_in_zones": "Piéton et véhicule présents ensemble",
        "objects_converging": "Rapprochement piéton-véhicule",
        "vehicle_decelerating": "Véhicule en décélération",
        "vehicle_stopped": "Véhicule à l'arrêt",
        "stop_line_crossed_no_deceleration": "Ligne d'arrêt franchie sans freinage",
        "id_lost_score_frozen": "Suivi temporairement perdu (score figé)",
        "interaction_closed_lost_id": "Interaction clôturée (perte de suivi)",
    }
    if raw in exact_map:
        return exact_map[raw]
    if raw.startswith("fast_vehicle_"):
        if group:
            return "Véhicule rapide (≥ 8 px/frame)"
        speed = raw.removeprefix("fast_vehicle_").replace("px_f", " px/frame")
        return f"Véhicule rapide ({speed})"
    if raw.startswith("close_distance_"):
        if group:
            return "Distance très proche (≤ 80 px)"
        dist = raw.removeprefix("close_distance_")
        return f"Distance très proche ({dist})"
    if raw.startswith("medium_distance_"):
        if group:
            return "Distance modérée (≤ 160 px)"
        dist = raw.removeprefix("medium_distance_")
        return f"Distance modérée ({dist})"
    if raw.startswith("sustained_proximity_"):
        if group:
            return "Proximité prolongée"
        frames = raw.removeprefix("sustained_proximity_").removesuffix("f")
        return f"Proximité prolongée ({frames} frames)"
    if raw.startswith("ttc_"):
        if group:
            return "Temps avant collision (TTC)"
        val = raw.removeprefix("ttc_")
        return f"Temps avant collision ({val})"
    return raw


def summarize_factors_fr(raw_factors: list[str]) -> list[str]:
    """Translate and deduplicate risk factors (avoid repeating speed/TTC variants)."""
    seen: list[str] = []
    for raw in raw_factors:
        label = translate_factor_fr(raw, group=True)
        if label not in seen:
            seen.append(label)
    return seen


def events_to_dataframe(events: list[EventRecord]) -> pd.DataFrame:
    """Convert EventRecord objects into a clean Pandas DataFrame for display/charts."""
    if not events:
        return pd.DataFrame(
            columns=[
                "id",
                "timestamp_start",
                "timestamp_end",
                "risk_category",
                "risk_score_max",
                "contributing_factors",
                "track_ids",
                "video_source",
                "resolved",
                "evidence_count",
            ]
        )
    rows = []
    for ev in events:
        fr_factors = summarize_factors_fr(ev.contributing_factors)
        rows.append(
            {
                "id": ev.id,
                "timestamp_start": ev.timestamp_start,
                "timestamp_end": ev.timestamp_end,
                "risk_category": ev.risk_category,
                "risk_score_max": ev.risk_score_max,
                "contributing_factors": ", ".join(fr_factors),
                "track_ids": ", ".join(str(t) for t in ev.track_ids),
                "video_source": Path(ev.video_source).name if ev.video_source else "",
                "resolved": ev.resolved,
                "evidence_count": len(ev.evidence_paths),
            }
        )
    return pd.DataFrame(rows)


def _list_available_videos(data_dir: Path) -> list[Path]:
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    found: list[Path] = []
    for sub in ("videos", "samples"):
        folder = data_dir / sub
        if folder.exists():
            found.extend(sorted(p for p in folder.iterdir() if p.suffix.lower() in exts))
    return found


def _list_annotated_videos(outputs_dir: Path) -> list[Path]:
    annotated_dir = outputs_dir / "annotated"
    if not annotated_dir.exists():
        return []
    videos = [
        p
        for p in annotated_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".mp4", ".avi", ".mov"}
        and not p.name.endswith(".tmp.mp4")
    ]
    return sorted(videos, key=lambda p: p.stat().st_mtime, reverse=True)


def _reset_outputs(outputs_dir: Path, db_path: Path) -> None:
    """Clear previous database, live snapshots, evidence frames, and annotated videos."""
    for target in (db_path, outputs_dir / "live_frame.jpg", outputs_dir / "live_state.json"):
        if target.exists():
            target.unlink(missing_ok=True)
    for folder_name in ("annotated", "events"):
        folder = outputs_dir / folder_name
        if folder.exists():
            for item in folder.iterdir():
                if item.name == ".gitkeep":
                    continue
                if item.is_dir():
                    shutil.rmtree(item, ignore_errors=True)
                else:
                    item.unlink(missing_ok=True)


def _inject_custom_css() -> None:
    import streamlit as st

    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 1.5rem;
            max-width: 1440px;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        [data-testid="stMetric"] {
            background: linear-gradient(145deg, rgba(30, 41, 59, 0.65), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 14px 18px;
            transition: border-color 0.2s ease;
        }
        [data-testid="stMetric"]:hover {
            border-color: rgba(56, 189, 248, 0.45);
        }
        [data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            color: #94A3B8;
            font-weight: 500;
        }
        [data-testid="stMetricValue"] {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .cs-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 14px 20px;
            margin-bottom: 14px;
            border-radius: 14px;
            background: linear-gradient(90deg, rgba(17, 24, 39, 0.95), rgba(15, 23, 42, 0.85));
            border: 1px solid rgba(56, 189, 248, 0.22);
        }
        .cs-brand {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .cs-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #F8FAFC;
            letter-spacing: -0.02em;
            margin: 0;
            line-height: 1.2;
        }
        .cs-sub {
            font-size: 0.85rem;
            color: #94A3B8;
            margin: 2px 0 0 0;
        }
        .cs-pill {
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            white-space: nowrap;
        }
        .cs-pill-ready {
            background: rgba(16, 185, 129, 0.14);
            color: #34D399;
            border: 1px solid rgba(52, 211, 153, 0.35);
        }
        .cs-pill-run {
            background: rgba(56, 189, 248, 0.14);
            color: #38BDF8;
            border: 1px solid rgba(56, 189, 248, 0.4);
        }
        .cs-badge {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 6px;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .cs-high { background: rgba(239,68,68,0.18); color: #F87171; border: 1px solid rgba(239,68,68,0.4); }
        .cs-medium { background: rgba(245,158,11,0.18); color: #FBBF24; border: 1px solid rgba(245,158,11,0.4); }
        .cs-low { background: rgba(16,185,129,0.18); color: #34D399; border: 1px solid rgba(16,185,129,0.4); }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        }
        .stTabs [data-baseweb="tab"] {
            padding: 10px 16px;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_header(is_running: bool) -> None:
    import streamlit as st

    pill_cls = "cs-pill-run" if is_running else "cs-pill-ready"
    pill_txt = "ANALYSE EN COURS" if is_running else "SYSTÈME PRÊT"

    st.markdown(
        f"""
        <div class="cs-header">
            <div class="cs-brand">
                <svg width="36" height="36" viewBox="0 0 36 36" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect width="36" height="36" rx="10" fill="#0EA5E9" fill-opacity="0.16" stroke="#38BDF8" stroke-width="1.5"/>
                    <path d="M9 26L14 10H22L27 26" stroke="#F8FAFC" stroke-width="2" stroke-linecap="round"/>
                    <path d="M13 22H23M14.5 17.5H21.5M16 13H20" stroke="#38BDF8" stroke-width="2" stroke-linecap="round"/>
                </svg>
                <div>
                    <div class="cs-title">CrossSafe</div>
                    <div class="cs-sub">Surveillance intelligente des passages piétons — Outil d'aide à l'analyse (non probatoire)</div>
                </div>
            </div>
            <span class="cs-pill {pill_cls}">● {pill_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_app() -> None:
    """Render the CrossSafe Streamlit dashboard."""
    import streamlit as st
    from crosssafe.ui.roi_editor import render_roi_editor

    st.set_page_config(
        page_title="CrossSafe — Surveillance Passages Piétons",
        page_icon=":material/security:",
        layout="wide",
    )
    _inject_custom_css()

    app_cfg = load_yaml(PROJECT_ROOT / "configs" / "app.yaml")
    paths_cfg = app_cfg.get("paths", {})
    outputs_dir = PROJECT_ROOT / paths_cfg.get("outputs_dir", "outputs")
    data_dir = PROJECT_ROOT / paths_cfg.get("data_dir", "data")
    db_path = PROJECT_ROOT / paths_cfg.get("database_path", "outputs/crosssafe.db")
    cam_cfg_path = PROJECT_ROOT / "configs" / "camera_01.yaml"

    repo = EventRepository(db_path)

    proc = st.session_state.get("analysis_proc")
    is_running = proc is not None and proc.poll() is None

    # Sidebar — Clean 4-section Pipeline Control
    with st.sidebar:
        st.markdown("### :material/tune: Contrôle du Pipeline")

        # 1. Video Source
        st.caption("1. SOURCE VIDÉO")
        source_mode = st.segmented_control(
            "Type de source",
            ["Fichier vidéo", "Webcam / RTSP"],
            default="Fichier vidéo",
            label_visibility="collapsed",
        )
        if source_mode is None:
            source_mode = "Fichier vidéo"

        selected_source: Path | str | None = None
        if source_mode == "Fichier vidéo":
            uploaded = st.file_uploader(
                "Importer (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov"],
            )
            if uploaded is not None:
                file_sig = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("last_uploaded_sig") != file_sig:
                    save_path = data_dir / "videos" / uploaded.name
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    save_path.write_bytes(uploaded.getbuffer())
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.success(f"Enregistrée : `{save_path.name}`")

            videos = _list_available_videos(data_dir)
            selected_source = st.selectbox(
                "Vidéo active",
                options=videos,
                format_func=lambda p: p.name if p else "",
            )
        else:
            stream_input = st.text_input(
                "Index webcam (0) ou URL RTSP",
                value="0",
            ).strip()
            selected_source = stream_input if stream_input else None

        st.divider()

        # 2. ROI & Calibration Configuration
        st.caption("2. ZONES & CALIBRATION")
        configs_dir = PROJECT_ROOT / "configs"
        dedicated_cfg = (
            resolve_camera_config_path(selected_source, configs_dir)
            if selected_source is not None
            else cam_cfg_path
        )
        read_cfg = dedicated_cfg if dedicated_cfg.exists() else cam_cfg_path

        geom = (
            CrosswalkGeometry.from_yaml(read_cfg)
            if read_cfg.exists()
            else CrosswalkGeometry()
        )
        cal = (
            CalibrationInfo.from_yaml(read_cfg)
            if read_cfg.exists()
            else CalibrationInfo()
        )
        roi_ok = bool(geom.crosswalk_roi)
        app_ok = bool(geom.approach_zone)
        stop_ok = bool(geom.stop_line)
        ttc_ok = is_ttc_enabled(cal)

        st.markdown(
            f"{':material/check_circle:' if roi_ok else ':material/cancel:'} Passage piéton ({len(geom.crosswalk_roi)} pts)\n\n"
            f"{':material/check_circle:' if app_ok else ':material/cancel:'} Zone d'approche ({len(geom.approach_zone)} pts)\n\n"
            f"{':material/check_circle:' if stop_ok else ':material/cancel:'} Ligne d'arrêt ({len(geom.stop_line)} pts)\n\n"
            f"{':material/check_circle:' if ttc_ok else ':material/warning:'} Calibration TTC"
            + (
                f" ({cal.pixels_per_meter:.1f} px/m)"
                if ttc_ok and cal.pixels_per_meter
                else " (désactivée)"
            )
        )
        if st.button(
            "Configurer ROI & TTC",
            icon=":material/center_focus_strong:",
            width="stretch",
            disabled=selected_source is None,
        ):
            st.session_state["show_roi_editor"] = True

        st.divider()

        # 3. Analysis Execution
        st.caption("3. EXÉCUTION")
        device_choice = st.selectbox("Accélération", ["auto", "cuda", "cpu"], index=0)

        with st.expander("Paramètres avancés", icon=":material/settings:"):
            precision_profiles = {
                "Rapide (YOLOv8n · 640px)": ("yolov8n.pt", 640),
                "Haute Précision (YOLOv8n · 960px)": ("yolov8n.pt", 960),
                "Ultra Précision (YOLOv8n · 1280px)": ("yolov8n.pt", 1280),
                "Modèle Avancé (YOLOv8s · 640px)": ("yolov8s.pt", 640),
            }
            chosen_profile = st.selectbox(
                "Qualité détection YOLO",
                options=list(precision_profiles.keys()),
                index=1,
                help="960px / 1280px améliore la détection des piétons éloignés et vélos.",
            )
            yolo_model_name, yolo_imgsz = precision_profiles[chosen_profile]
            conf_val = st.slider(
                "Seuil confiance YOLO",
                min_value=0.20,
                max_value=0.65,
                value=0.35,
                step=0.05,
            )
            high_thresh_val = st.slider(
                "Seuil alerte HIGH",
                min_value=0.50,
                max_value=0.85,
                value=0.65,
                step=0.05,
            )

        if is_running:
            st.info("Analyse en cours (mise à jour auto)...", icon=":material/hourglass_top:")
            if st.button(
                "Arrêter l'analyse",
                icon=":material/stop_circle:",
                width="stretch",
            ):
                proc.terminate()
                st.session_state["analysis_proc"] = None
                st.toast("Analyse arrêtée.", icon=":material/stop:")
                st.rerun()

        if st.button(
            "Lancer l'analyse",
            icon=":material/play_arrow:",
            width="stretch",
            type="primary",
            disabled=selected_source is None or is_running,
        ):
            assert selected_source is not None
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_video.py"),
                "--source",
                str(selected_source),
                "--mode",
                "full",
                "--device",
                device_choice,
                "--camera-config",
                str(read_cfg),
                "--conf",
                f"{conf_val:.2f}",
                "--high-thresh",
                f"{high_thresh_val:.2f}",
                "--model",
                yolo_model_name,
                "--imgsz",
                str(yolo_imgsz),
            ]
            st.session_state["analysis_proc"] = subprocess.Popen(
                cmd, cwd=str(PROJECT_ROOT)
            )
            st.toast("Analyse lancée en arrière-plan.", icon=":material/rocket_launch:")
            st.rerun()

        st.divider()

        # 4. Refresh & Maintenance
        st.caption("4. ACTUALISATION & DONNÉES")
        auto_refresh = st.checkbox("Rafraîchissement auto (Live)", value=False)
        c_ref, c_rst = st.columns(2)
        with c_ref:
            if st.button(
                "Rafraîchir",
                icon=":material/refresh:",
                width="stretch",
            ):
                st.rerun()
        with c_rst:
            if st.button(
                "Réinitialiser",
                icon=":material/delete_sweep:",
                width="stretch",
                disabled=is_running,
                help="Efface les anciens événements, preuves et vidéos analysées.",
            ):
                _reset_outputs(outputs_dir, db_path)
                st.toast("Données réinitialisées.", icon=":material/check_circle:")
                st.rerun()

    _render_header(is_running)

    # ROI Editor Mode
    if st.session_state.get("show_roi_editor", False) and selected_source is not None:
        render_roi_editor(selected_source, dedicated_cfg)
        return

    all_events = repo.list_events()
    df_all = events_to_dataframe(all_events)

    # Top KPIs (concise labels, zero truncation)
    c1, c2, c3, c4 = st.columns(4)
    high_unreviewed = sum(
        1 for e in all_events if e.risk_category == "HIGH" and not e.resolved
    )
    avg_score = (
        sum(e.risk_score_max for e in all_events) / len(all_events)
        if all_events
        else 0.0
    )
    live_state = load_live_state(outputs_dir)
    live_fps = f"{live_state['fps']:.1f}" if live_state else "N/A"

    c1.metric("Total événements", len(all_events))
    c2.metric("HIGH en attente", high_unreviewed)
    c3.metric("Score max moyen", f"{avg_score:.2f}")
    c4.metric("Vitesse (FPS)", live_fps)

    tab_live, tab_events, tab_stats, tab_evidence = st.tabs(
        [
            ":material/monitoring: Supervision Live",
            ":material/list_alt: Événements",
            ":material/analytics: Analytique",
            ":material/photo_library: Preuves",
        ]
    )

    # 1. Supervision Live + Alert Queue
    with tab_live:
        live_img = outputs_dir / "live_frame.jpg"
        annotated_videos = _list_annotated_videos(outputs_dir)

        # Auto-prioritize annotated video matching selected_source
        if isinstance(selected_source, Path) and annotated_videos:
            stem_prefix = f"{selected_source.stem}_"
            annotated_videos.sort(
                key=lambda p: (
                    0 if p.name.startswith(stem_prefix) else 1,
                    -p.stat().st_mtime,
                )
            )

        col_media, col_queue = st.columns([1.9, 1.15])
        chosen_vid: Path | None = None
        with col_media:
            view_options = []
            if annotated_videos and not is_running:
                view_options.append("Vidéo analysée")
            if live_img.exists():
                view_options.append("Flux temps réel")
            if annotated_videos and is_running:
                view_options.append("Vidéo analysée")

            if not view_options:
                st.warning(
                    "Aucun résultat disponible. Sélectionnez une vidéo et cliquez sur **Lancer l'analyse**.",
                    icon=":material/info:",
                )
            else:
                default_view = "Flux temps réel" if is_running and "Flux temps réel" in view_options else view_options[0]
                chosen_view = (
                    st.segmented_control(
                        "Affichage",
                        options=view_options,
                        default=default_view,
                        label_visibility="collapsed",
                    )
                    if len(view_options) > 1
                    else view_options[0]
                )
                if chosen_view is None:
                    chosen_view = default_view

                if chosen_view == "Vidéo analysée":
                    chosen_vid = st.selectbox(
                        "Séquence annotée",
                        options=annotated_videos,
                        format_func=lambda p: p.name,
                    )
                    if chosen_vid is not None:
                        st.video(str(chosen_vid))
                else:
                    st.image(
                        str(live_img),
                        caption="Dernière frame annotée",
                        width="stretch",
                    )

            # Compact telemetry strip (no redundant FPS)
            if live_state:
                cat = live_state.get("risk_category", "LOW")
                score = live_state.get("risk_score", 0.0)
                ttc = live_state.get("ttc_seconds")
                ttc_str = f"{ttc:.2f} s" if ttc is not None else "N/A"
                src_name = Path(str(live_state.get("source", "N/A"))).name

                with st.container(border=True):
                    s1, s2, s3 = st.columns(3)
                    s1.metric("Risque actuel", f"{cat} ({score:.2f})")
                    s2.metric("Frame courante", f"{live_state.get('frame_idx', 0)}")
                    s3.metric("TTC estimé", ttc_str)
                    st.caption(f":material/movie: Source : `{src_name}`")

                    factors = live_state.get("contributing_factors", [])
                    if factors:
                        fr_list = " • ".join(translate_factor_fr(f) for f in factors)
                        st.caption(f"**Facteurs actifs :** {fr_list}")

        with col_queue:
            target_stem: str | None = None
            if chosen_vid is not None:
                stem = chosen_vid.stem
                for suffix in ("_full", "_track", "_detect"):
                    if stem.endswith(suffix):
                        stem = stem[: -len(suffix)]
                        break
                target_stem = stem
            elif selected_source is not None:
                target_stem = (
                    selected_source.stem
                    if isinstance(selected_source, Path)
                    else str(selected_source)
                )

            only_current_vid = st.checkbox(
                "Cette vidéo uniquement",
                value=True,
                key="queue_only_current_vid",
                disabled=target_stem is None,
            )
            if only_current_vid and target_stem is not None:
                scoped_events = [
                    e
                    for e in all_events
                    if Path(e.video_source).stem == target_stem
                    or e.video_source == target_stem
                ]
            else:
                scoped_events = all_events

            pending_events = [e for e in scoped_events if not e.resolved]
            q_head, q_btn = st.columns([1.2, 1])
            with q_head:
                st.markdown("#### :material/notifications_active: File d'alertes")
                st.caption(f"**{len(pending_events)}** en attente")
            with q_btn:
                if pending_events and st.button(
                    "Tout valider",
                    icon=":material/done_all:",
                    width="stretch",
                ):
                    for pe in pending_events:
                        repo.mark_resolved(pe.id, resolved=True)
                    st.rerun()

            queue_filter = st.segmented_control(
                "Filtre alertes",
                ["Toutes", "En attente", "HIGH"],
                default="Toutes",
                label_visibility="collapsed",
                key="queue_filter",
            )
            queue_events = scoped_events
            if queue_filter == "En attente":
                queue_events = pending_events
            elif queue_filter == "HIGH":
                queue_events = [e for e in scoped_events if e.risk_category == "HIGH"]

            if not queue_events:
                st.info("Aucun événement pour ce filtre.", icon=":material/filter_list:")
            else:
                with st.container(height=490):
                    for ev in queue_events[:25]:
                        cat_cls = (
                            "cs-high"
                            if ev.risk_category == "HIGH"
                            else ("cs-medium" if ev.risk_category == "MEDIUM" else "cs-low")
                        )
                        status_txt = "Examiné" if ev.resolved else "En attente"
                        reasons = summarize_factors_fr(ev.contributing_factors)
                        reasons_txt = (
                            " • ".join(reasons) if reasons else "Interaction détectée"
                        )
                        with st.container(border=True):
                            c_info, c_act = st.columns([2.1, 1.05])
                            with c_info:
                                st.markdown(
                                    f"**Event #{ev.id}** &nbsp;"
                                    f"<span class='cs-badge {cat_cls}'>{ev.risk_category} · {ev.risk_score_max:.2f}</span>",
                                    unsafe_allow_html=True,
                                )
                                st.caption(
                                    f"{status_txt} · {ev.timestamp_start[-8:]}\n\n"
                                    f"**Raison :** {reasons_txt}"
                                )
                            with c_act:
                                btn_txt = "Rouvrir" if ev.resolved else "Valider"
                                if st.button(
                                    btn_txt,
                                    key=f"queue_btn_{ev.id}",
                                    width="stretch",
                                ):
                                    repo.mark_resolved(ev.id, resolved=not ev.resolved)
                                    st.rerun()

    # 2. Events Table & Export
    with tab_events:
        f1, f2, f3 = st.columns(3)
        cat_filter = f1.selectbox("Catégorie", ["TOUTES", "HIGH", "MEDIUM", "LOW"])
        status_filter = f2.selectbox("Statut", ["TOUS", "Non examinés", "Examinés"])
        sources = sorted({e.video_source for e in all_events})
        src_filter = f3.selectbox("Source vidéo", ["TOUTES"] + sources)

        filtered = repo.list_events(
            category=None if cat_filter == "TOUTES" else cat_filter,
            video_source=None if src_filter == "TOUTES" else src_filter,
            resolved=(
                None if status_filter == "TOUS" else (status_filter == "Examinés")
            ),
        )
        df_filtered = events_to_dataframe(filtered)
        st.dataframe(
            df_filtered,
            width="stretch",
            hide_index=True,
            column_config={
                "id": st.column_config.NumberColumn("ID", width="small"),
                "timestamp_start": "Début",
                "timestamp_end": "Fin",
                "risk_category": "Risque",
                "risk_score_max": st.column_config.NumberColumn(
                    "Score max", format="%.2f"
                ),
                "contributing_factors": "Facteurs",
                "track_ids": "Track IDs",
                "video_source": "Vidéo",
                "resolved": st.column_config.CheckboxColumn("Examiné"),
                "evidence_count": st.column_config.NumberColumn("Preuves", width="small"),
            },
        )

        if filtered:
            st.divider()
            col_sel, col_btn, col_csv, col_json = st.columns([2, 1.3, 1.2, 1.2])
            with col_sel:
                event_ids = [e.id for e in filtered]
                chosen_id = st.selectbox(
                    "Événement à mettre à jour",
                    event_ids,
                    key="resolve_select",
                )
            chosen_ev = next(e for e in filtered if e.id == chosen_id)
            new_state = not chosen_ev.resolved
            btn_label = "Marquer examiné" if new_state else "Rouvrir"
            btn_icon = ":material/check_circle:" if new_state else ":material/undo:"

            with col_btn:
                st.write("")
                st.write("")
                if st.button(btn_label, icon=btn_icon, width="stretch"):
                    repo.mark_resolved(chosen_id, resolved=new_state)
                    st.rerun()

            csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
            json_payload = json.dumps(
                {
                    "total_events": len(filtered),
                    "events": df_filtered.to_dict(orient="records"),
                },
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")

            with col_csv:
                st.write("")
                st.write("")
                st.download_button(
                    "Export CSV",
                    data=csv_bytes,
                    file_name="crosssafe_events.csv",
                    mime="text/csv",
                    icon=":material/download:",
                    width="stretch",
                )
            with col_json:
                st.write("")
                st.write("")
                st.download_button(
                    "Export JSON",
                    data=json_payload,
                    file_name="crosssafe_events.json",
                    mime="application/json",
                    icon=":material/download:",
                    width="stretch",
                )

    # 3. Analytics (Dark-transparent Plotly charts, no duplicate KPIs)
    with tab_stats:
        if df_all.empty:
            st.info("Aucun événement en base pour générer les graphiques.", icon=":material/analytics:")
        else:
            stat_sources = sorted({e.video_source for e in all_events})
            stat_src = st.selectbox(
                "Filtrer par source vidéo",
                ["Toutes les vidéos"] + stat_sources,
                key="stats_src_filter",
            )
            stats_events = (
                all_events
                if stat_src == "Toutes les vidéos"
                else [e for e in all_events if e.video_source == stat_src]
            )
            df_chart = events_to_dataframe(stats_events)
            color_map = {"HIGH": "#EF4444", "MEDIUM": "#F59E0B", "LOW": "#10B981"}
            chart_layout = dict(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(t=48, b=24, l=20, r=24),
            )

            col_a, col_b = st.columns(2)
            with col_a:
                cat_counts = (
                    df_chart["risk_category"]
                    .value_counts()
                    .rename_axis("risk_category")
                    .reset_index(name="count")
                )
                fig_pie = px.pie(
                    cat_counts,
                    names="risk_category",
                    values="count",
                    color="risk_category",
                    hole=0.58,
                    title="Répartition par niveau de risque",
                    color_discrete_map=color_map,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+value")
                fig_pie.update_layout(**chart_layout)
                st.plotly_chart(fig_pie, width="stretch")

            with col_b:
                df_timeline = df_chart.sort_values("id").copy()
                df_timeline["event_label"] = "#" + df_timeline["id"].astype(str)
                fig_timeline = px.bar(
                    df_timeline,
                    x="event_label",
                    y="risk_score_max",
                    color="risk_category",
                    title="Score max par événement",
                    labels={
                        "event_label": "Événement",
                        "risk_score_max": "Score max",
                        "risk_category": "Niveau",
                    },
                    color_discrete_map=color_map,
                )
                fig_timeline.add_hline(
                    y=0.35,
                    line_dash="dash",
                    line_color="#F59E0B",
                    annotation_text="MEDIUM (0.35)",
                    annotation_position="top left",
                )
                fig_timeline.add_hline(
                    y=0.65,
                    line_dash="dash",
                    line_color="#EF4444",
                    annotation_text="HIGH (0.65)",
                    annotation_position="top left",
                )
                fig_timeline.update_yaxes(range=[0, 1.05], gridcolor="rgba(148,163,184,0.12)")
                fig_timeline.update_layout(bargap=0.25, **chart_layout)
                st.plotly_chart(fig_timeline, width="stretch")

            col_c, col_d = st.columns(2)
            with col_c:
                bins = [0.0, 0.20, 0.35, 0.50, 0.65, 0.80, 1.01]
                bin_labels = [
                    "0.00–0.20 (LOW)",
                    "0.20–0.35 (LOW)",
                    "0.35–0.50 (MEDIUM)",
                    "0.50–0.65 (MEDIUM)",
                    "0.65–0.80 (HIGH)",
                    "0.80–1.00 (HIGH)",
                ]
                bin_cats = ["LOW", "LOW", "MEDIUM", "MEDIUM", "HIGH", "HIGH"]
                binned = pd.cut(
                    df_chart["risk_score_max"],
                    bins=bins,
                    labels=bin_labels,
                    include_lowest=True,
                    right=False,
                )
                counts_by_bin = binned.value_counts().reindex(bin_labels, fill_value=0)
                df_dist = pd.DataFrame(
                    {
                        "tranche": bin_labels,
                        "count": counts_by_bin.values,
                        "Niveau": bin_cats,
                    }
                )
                fig_hist = px.bar(
                    df_dist,
                    x="tranche",
                    y="count",
                    text="count",
                    color="Niveau",
                    title="Répartition par tranche de score",
                    labels={"tranche": "Tranche de score", "count": "Événements"},
                    color_discrete_map=color_map,
                )
                fig_hist.update_traces(textposition="outside", cliponaxis=False)
                max_bin = max(1, int(df_dist["count"].max()))
                fig_hist.update_yaxes(
                    range=[0, max_bin * 1.18], gridcolor="rgba(148,163,184,0.12)"
                )
                fig_hist.update_layout(**chart_layout)
                st.plotly_chart(fig_hist, width="stretch")

            with col_d:
                factor_counts: Counter[str] = Counter()
                for ev in stats_events:
                    grouped_factors = {
                        translate_factor_fr(f, group=True)
                        for f in ev.contributing_factors
                    }
                    factor_counts.update(grouped_factors)
                if factor_counts:
                    df_factors = pd.DataFrame(
                        factor_counts.most_common(10),
                        columns=["factor", "occurrences"],
                    ).sort_values("occurrences", ascending=True)
                    fig_factors = px.bar(
                        df_factors,
                        x="occurrences",
                        y="factor",
                        orientation="h",
                        text="occurrences",
                        title="Principaux facteurs contributeurs",
                        labels={"occurrences": "Nombre d'événements", "factor": ""},
                        color_discrete_sequence=["#38BDF8"],
                    )
                    max_occ = int(df_factors["occurrences"].max())
                    fig_factors.update_traces(textposition="outside", cliponaxis=False)
                    fig_factors.update_xaxes(
                        range=[0, max_occ * 1.15], gridcolor="rgba(148,163,184,0.12)"
                    )
                    fig_factors.update_layout(**chart_layout)
                    st.plotly_chart(fig_factors, width="stretch")
                else:
                    st.info("Aucun facteur contributeur enregistré.")

    # 4. Evidence Gallery
    with tab_evidence:
        if not all_events:
            st.info("Aucune preuve enregistrée pour le moment.", icon=":material/photo_library:")
        else:
            ev_id = st.selectbox(
                "Sélectionner un événement",
                options=[e.id for e in all_events],
                format_func=lambda eid: next(
                    f"Event #{e.id} — {e.risk_category} ({e.risk_score_max:.2f}) | {e.timestamp_start}"
                    for e in all_events
                    if e.id == eid
                ),
            )
            ev_obj = next(e for e in all_events if e.id == ev_id)
            fr_ev_factors = summarize_factors_fr(ev_obj.contributing_factors)
            reasons_line = " • ".join(fr_ev_factors) if fr_ev_factors else "Interaction détectée"
            with st.container(border=True):
                st.markdown(
                    f"**Track IDs :** `{ev_obj.track_ids}` &nbsp;|&nbsp; "
                    f"**Raisons du risque :** {reasons_line}"
                )
            valid_paths = [p for p in ev_obj.evidence_paths if Path(p).exists()]
            if not valid_paths:
                st.warning("Aucun fichier image trouvé pour cet événement.")
            else:
                cols = st.columns(min(3, len(valid_paths)))
                for idx, img_path in enumerate(valid_paths):
                    col = cols[idx % len(cols)]
                    col.image(
                        img_path,
                        width="stretch",
                    )
                    col.caption(f"**{Path(img_path).name}** — {reasons_line}")

    if auto_refresh or is_running:
        time.sleep(1.5)
        st.rerun()


if __name__ == "__main__":
    render_app()
