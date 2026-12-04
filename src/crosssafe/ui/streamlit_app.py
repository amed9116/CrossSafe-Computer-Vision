"""CrossSafe Phase 7 — Interactive Streamlit Dashboard."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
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
        fr_factors = [translate_factor_fr(f) for f in ev.contributing_factors]
        rows.append(
            {
                "id": ev.id,
                "timestamp_start": ev.timestamp_start,
                "timestamp_end": ev.timestamp_end,
                "risk_category": ev.risk_category,
                "risk_score_max": ev.risk_score_max,
                "contributing_factors": ", ".join(fr_factors),
                "track_ids": ", ".join(str(t) for t in ev.track_ids),
                "video_source": ev.video_source,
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


def render_app() -> None:
    """Render the CrossSafe Streamlit dashboard."""
    import streamlit as st
    from crosssafe.ui.roi_editor import render_roi_editor

    st.set_page_config(
        page_title="CrossSafe — Surveillance Passages Piétons",
        page_icon="🚦",
        layout="wide",
    )

    app_cfg = load_yaml(PROJECT_ROOT / "configs" / "app.yaml")
    paths_cfg = app_cfg.get("paths", {})
    outputs_dir = PROJECT_ROOT / paths_cfg.get("outputs_dir", "outputs")
    data_dir = PROJECT_ROOT / paths_cfg.get("data_dir", "data")
    db_path = PROJECT_ROOT / paths_cfg.get("database_path", "outputs/crosssafe.db")
    cam_cfg_path = PROJECT_ROOT / "configs" / "camera_01.yaml"

    repo = EventRepository(db_path)

    # Header
    st.title("🚦 CrossSafe — Surveillance des Passages Piétons")
    st.caption(
        "ℹ️ Outil d'aide à la surveillance : les alertes signalent des **situations potentiellement "
        "dangereuses à examiner**, jamais des preuves juridiques d'infraction."
    )

    # Sidebar — Organized in 4 clear sections
    with st.sidebar:
        st.header("⚙️ Contrôle du Pipeline")

        # 1. Video Source
        st.subheader("1. Source Vidéo")
        source_mode = st.radio(
            "Type de source",
            ["📁 Fichier vidéo", "📷 Webcam / Flux RTSP"],
            horizontal=True,
            label_visibility="collapsed",
        )

        selected_source: Path | str | None = None
        if source_mode == "📁 Fichier vidéo":
            uploaded = st.file_uploader(
                "Importer une vidéo (.mp4, .avi, .mov)",
                type=["mp4", "avi", "mov"],
            )
            if uploaded is not None:
                file_sig = f"{uploaded.name}:{uploaded.size}"
                if st.session_state.get("last_uploaded_sig") != file_sig:
                    save_path = data_dir / "videos" / uploaded.name
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    save_path.write_bytes(uploaded.getbuffer())
                    st.session_state["last_uploaded_sig"] = file_sig
                    st.success(f"Vidéo enregistrée : `{save_path.name}`")

            videos = _list_available_videos(data_dir)
            selected_source = st.selectbox(
                "Vidéo sélectionnée",
                options=videos,
                format_func=lambda p: p.name if p else "",
            )
        else:
            stream_input = st.text_input(
                "Index webcam (ex: 0) ou URL RTSP",
                value="0",
                help="Saisissez 0 pour la webcam par défaut ou une URL rtsp://...",
            ).strip()
            selected_source = stream_input if stream_input else None

        st.divider()

        # 2. ROI & Calibration Configuration (per-video profile)
        st.subheader("2. Zones & Calibration")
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
            f"- {'✅' if roi_ok else '❌'} Passage piéton ({len(geom.crosswalk_roi)} pts)\n"
            f"- {'✅' if app_ok else '❌'} Zone d'approche ({len(geom.approach_zone)} pts)\n"
            f"- {'✅' if stop_ok else '❌'} Ligne d'arrêt ({len(geom.stop_line)} pts)\n"
            f"- {'✅' if ttc_ok else '⚠️'} Calibration TTC"
            + (f" ({cal.pixels_per_meter:.1f} px/m)" if ttc_ok and cal.pixels_per_meter else " (désactivé)")
        )
        if st.button(
            "🎯 Configurer ROI & Calibration",
            width="stretch",
            disabled=selected_source is None,
        ):
            st.session_state["show_roi_editor"] = True

        st.divider()

        # 3. Analysis Execution
        st.subheader("3. Analyse")
        device_choice = st.selectbox("Accélération", ["auto", "cuda", "cpu"], index=0)

        proc = st.session_state.get("analysis_proc")
        is_running = proc is not None and proc.poll() is None

        if is_running:
            st.info("⏳ Analyse en cours en arrière-plan...")

        if st.button(
            "▶️ Lancer l'analyse",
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
            ]
            st.session_state["analysis_proc"] = subprocess.Popen(
                cmd, cwd=str(PROJECT_ROOT)
            )
            st.toast("Analyse lancée en arrière-plan !", icon="🚀")
            st.rerun()

        st.divider()

        # 4. Refresh
        st.subheader("4. Actualisation")
        auto_refresh = st.checkbox("Rafraîchissement auto (Live)", value=False)
        if st.button("🔄 Rafraîchir maintenant", width="stretch"):
            st.rerun()

    # If ROI editor is open, render only the ROI editor
    if st.session_state.get("show_roi_editor", False) and selected_source is not None:
        render_roi_editor(selected_source, dedicated_cfg)
        return

    all_events = repo.list_events()
    df_all = events_to_dataframe(all_events)

    # Top KPIs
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

    c1.metric("Événements enregistrés", len(all_events))
    c2.metric("HIGH non examinés", high_unreviewed)
    c3.metric("Score max moyen", f"{avg_score:.2f}")
    c4.metric("FPS observé", live_fps)

    tab_live, tab_events, tab_stats, tab_evidence = st.tabs(
        ["📹 Vidéo & Live", "📋 Événements", "📊 Statistiques", "🖼️ Preuves"]
    )

    # 1. Video & Live View + Live Alert Queue
    with tab_live:
        live_img = outputs_dir / "live_frame.jpg"
        annotated_videos = _list_annotated_videos(outputs_dir)

        col_media, col_queue = st.columns([1.9, 1.1])
        with col_media:
            view_options = []
            if annotated_videos:
                view_options.append("🎬 Vidéo analysée")
            if live_img.exists():
                view_options.append("📸 Dernière frame Live")

            if not view_options:
                st.warning(
                    "Aucun résultat disponible. Importez une vidéo et cliquez sur **▶️ Lancer l'analyse**."
                )
            else:
                chosen_view = (
                    st.radio(
                        "Affichage :",
                        options=view_options,
                        horizontal=True,
                        label_visibility="collapsed",
                    )
                    if len(view_options) > 1
                    else view_options[0]
                )

                if chosen_view == "🎬 Vidéo analysée":
                    chosen_vid = st.selectbox(
                        "Vidéo annotée",
                        options=annotated_videos,
                        format_func=lambda p: p.name,
                    )
                    if chosen_vid is not None:
                        st.video(str(chosen_vid))
                else:
                    st.image(
                        str(live_img),
                        caption="Dernière frame annotée en temps réel",
                        width="stretch",
                    )

            # Compact live telemetry strip under video
            if live_state:
                cat = live_state.get("risk_category", "LOW")
                score = live_state.get("risk_score", 0.0)
                badge_icon = "🔴" if cat == "HIGH" else ("🟠" if cat == "MEDIUM" else "🟢")
                ttc = live_state.get("ttc_seconds")
                ttc_str = f"{ttc:.2f} s" if ttc is not None else "N/A"
                src_name = Path(str(live_state.get("source", "N/A"))).name

                s1, s2, s3 = st.columns(3)
                s1.metric("Risque actuel", f"{badge_icon} {cat} ({score:.2f})")
                s2.metric("Frame courante", f"{live_state.get('frame_idx', 0)}")
                s3.metric("TTC", ttc_str)
                st.caption(f"📁 Source : `{src_name}`")

                factors = live_state.get("contributing_factors", [])
                if factors:
                    fr_list = " • ".join(translate_factor_fr(f) for f in factors)
                    st.caption(f"**Facteurs actifs :** {fr_list}")

        with col_queue:
            pending_events = [e for e in all_events if not e.resolved]
            q_head, q_btn = st.columns([2, 1])
            with q_head:
                st.subheader(f"🚨 Alertes ({len(pending_events)} en attente)")
            with q_btn:
                if pending_events and st.button("✅ Tout valider", width="stretch"):
                    for pe in pending_events:
                        repo.mark_resolved(pe.id, resolved=True)
                    st.rerun()

            queue_filter = st.radio(
                "Filtre file d'alertes :",
                ["Toutes", "Non examinées", "HIGH uniquement"],
                horizontal=True,
                label_visibility="collapsed",
                key="queue_filter",
            )
            queue_events = all_events
            if queue_filter == "Non examinées":
                queue_events = pending_events
            elif queue_filter == "HIGH uniquement":
                queue_events = [e for e in all_events if e.risk_category == "HIGH"]

            if not queue_events:
                st.info("Aucun événement pour ce filtre.")
            else:
                with st.container(height=470):
                    for ev in queue_events[:25]:
                        icon = (
                            "🔴"
                            if ev.risk_category == "HIGH"
                            else ("🟠" if ev.risk_category == "MEDIUM" else "🟢")
                        )
                        status_txt = "✅ Examiné" if ev.resolved else "⏳ En attente"
                        main_factor = (
                            translate_factor_fr(ev.contributing_factors[0])
                            if ev.contributing_factors
                            else "Interaction détectée"
                        )
                        with st.container(border=True):
                            c_info, c_act = st.columns([2.2, 1])
                            with c_info:
                                st.markdown(
                                    f"**{icon} Event #{ev.id}** — `{ev.risk_category}` "
                                    f"(**{ev.risk_score_max:.2f}**)"
                                )
                                st.caption(
                                    f"{status_txt} · {ev.timestamp_start[-8:]}\n\n"
                                    f"{main_factor}"
                                )
                            with c_act:
                                btn_txt = "↩️" if ev.resolved else "Examiner"
                                if st.button(
                                    btn_txt,
                                    key=f"queue_btn_{ev.id}",
                                    width="stretch",
                                ):
                                    repo.mark_resolved(ev.id, resolved=not ev.resolved)
                                    st.rerun()

    # 2. Events Table & Review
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
            col_sel, col_btn = st.columns([3, 1])
            with col_sel:
                event_ids = [e.id for e in filtered]
                chosen_id = st.selectbox(
                    "Sélectionner un événement à mettre à jour",
                    event_ids,
                    key="resolve_select",
                )
            chosen_ev = next(e for e in filtered if e.id == chosen_id)
            new_state = not chosen_ev.resolved
            btn_label = (
                "✅ Marquer comme examiné"
                if new_state
                else "↩️ Marquer comme non examiné"
            )
            with col_btn:
                st.write("")
                st.write("")
                if st.button(btn_label, width="stretch"):
                    repo.mark_resolved(chosen_id, resolved=new_state)
                    st.rerun()

        if all_events:
            st.divider()
            st.subheader("📥 Export des rapports (Phase 8)")
            dl1, dl2 = st.columns(2)
            csv_bytes = df_filtered.to_csv(index=False).encode("utf-8")
            json_payload = json.dumps(
                {
                    "total_events": len(filtered),
                    "events": df_filtered.to_dict(orient="records"),
                },
                indent=2,
                ensure_ascii=False,
            ).encode("utf-8")
            with dl1:
                st.download_button(
                    "📥 Télécharger CSV (Événements filtrés)",
                    data=csv_bytes,
                    file_name="crosssafe_events.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with dl2:
                st.download_button(
                    "📥 Télécharger JSON (Événements filtrés)",
                    data=json_payload,
                    file_name="crosssafe_events.json",
                    mime="application/json",
                    width="stretch",
                )

    # 3. Statistics (Plotly)
    with tab_stats:
        if df_all.empty:
            st.info("Aucun événement en base pour générer les graphiques.")
        else:
            stat_sources = sorted({e.video_source for e in all_events})
            stat_src = st.selectbox(
                "Filtrer les statistiques par vidéo",
                ["Toutes les vidéos"] + stat_sources,
                key="stats_src_filter",
            )
            stats_events = (
                all_events
                if stat_src == "Toutes les vidéos"
                else [e for e in all_events if e.video_source == stat_src]
            )
            df_chart = events_to_dataframe(stats_events)

            # Summary metrics for the selected scope
            n_high = sum(1 for e in stats_events if e.risk_category == "HIGH")
            n_med = sum(1 for e in stats_events if e.risk_category == "MEDIUM")
            n_low = sum(1 for e in stats_events if e.risk_category == "LOW")
            n_res = sum(1 for e in stats_events if e.resolved)
            pct_res = (100.0 * n_res / len(stats_events)) if stats_events else 0.0

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("🔴 Événements HIGH", n_high)
            m2.metric("🟠 Événements MEDIUM", n_med)
            m3.metric("🟢 Événements LOW", n_low)
            m4.metric("✅ Taux d'examen", f"{pct_res:.0f}% ({n_res}/{len(stats_events)})")

            st.divider()

            color_map = {"HIGH": "#ef4444", "MEDIUM": "#f59e0b", "LOW": "#10b981"}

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
                    hole=0.55,
                    title="Répartition par niveau de risque",
                    color_discrete_map=color_map,
                )
                fig_pie.update_traces(textposition="inside", textinfo="percent+value")
                fig_pie.update_layout(margin=dict(t=45, b=20, l=20, r=20))
                st.plotly_chart(fig_pie, width="stretch")

            with col_b:
                df_timeline = df_chart.sort_values("id").copy()
                df_timeline["event_label"] = "#" + df_timeline["id"].astype(str)
                fig_timeline = px.bar(
                    df_timeline,
                    x="event_label",
                    y="risk_score_max",
                    color="risk_category",
                    title="Score max par événement (seuils 0.35 / 0.65)",
                    labels={
                        "event_label": "Événement",
                        "risk_score_max": "Score max",
                        "risk_category": "Niveau de risque",
                    },
                    color_discrete_map=color_map,
                )
                fig_timeline.add_hline(
                    y=0.35, line_dash="dash", line_color="#f59e0b", annotation_text="MEDIUM (0.35)"
                )
                fig_timeline.add_hline(
                    y=0.65, line_dash="dash", line_color="#ef4444", annotation_text="HIGH (0.65)"
                )
                fig_timeline.update_yaxes(range=[0, 1.05])
                fig_timeline.update_layout(margin=dict(t=45, b=20, l=20, r=20))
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
                        "Niveau de risque": bin_cats,
                    }
                )
                fig_hist = px.bar(
                    df_dist,
                    x="tranche",
                    y="count",
                    text="count",
                    color="Niveau de risque",
                    title="Répartition par tranche de score de risque",
                    labels={"tranche": "Tranche de score", "count": "Nombre d'événements"},
                    color_discrete_map=color_map,
                )
                fig_hist.update_traces(textposition="outside", cliponaxis=False)
                max_bin = max(1, int(df_dist["count"].max()))
                fig_hist.update_yaxes(range=[0, max_bin * 1.18])
                fig_hist.update_layout(margin=dict(t=45, b=20, l=20, r=20))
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
                        color_discrete_sequence=["#38bdf8"],
                    )
                    max_occ = int(df_factors["occurrences"].max())
                    fig_factors.update_traces(textposition="outside", cliponaxis=False)
                    fig_factors.update_xaxes(range=[0, max_occ * 1.15])
                    fig_factors.update_layout(margin=dict(t=45, b=20, l=20, r=40))
                    st.plotly_chart(fig_factors, width="stretch")
                else:
                    st.info("Aucun facteur contributeur enregistré.")

    # 4. Evidence Gallery
    with tab_evidence:
        if not all_events:
            st.info("Aucune preuve enregistrée pour le moment.")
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
            fr_ev_factors = [translate_factor_fr(f) for f in ev_obj.contributing_factors]
            st.markdown(
                f"**Track IDs :** `{ev_obj.track_ids}` &nbsp;|&nbsp; "
                f"**Facteurs :** {', '.join(fr_ev_factors)}"
            )
            valid_paths = [p for p in ev_obj.evidence_paths if Path(p).exists()]
            if not valid_paths:
                st.warning("Aucun fichier image trouvé pour cet événement.")
            else:
                cols = st.columns(min(3, len(valid_paths)))
                for idx, img_path in enumerate(valid_paths):
                    cols[idx % len(cols)].image(
                        img_path,
                        caption=Path(img_path).name,
                        width="stretch",
                    )

    if auto_refresh:
        time.sleep(1.5)
        st.rerun()


if __name__ == "__main__":
    render_app()
