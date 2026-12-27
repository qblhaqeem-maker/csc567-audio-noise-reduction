import inspect
import os
import gradio as gr
import matplotlib.pyplot as plt
from src.audio_io import load_and_preprocess_wav, save_wav
from src.dsp_filters import (
    compute_single_sided_fft,
    design_and_apply_filter,
    measure_noise_reduction,
)
from src.visualizer import (
    create_comparison_figure,
    create_four_families_figure,
    create_order_experiment_figure,
    create_original_figure,
)

BTYPE_MAP = {
    "Low-pass (LPF)": "lowpass",
    "High-pass (HPF)": "highpass",
    "Band-pass (BPF)": "bandpass",
    "Band-stop (BSF)": "bandstop",
}

FAMILIES = [
    "Butterworth",
    "Chebyshev Type I",
    "Chebyshev Type II",
    "Elliptic",
]

APP_THEME = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="slate",
    neutral_hue="slate",
    radius_size="md",
    spacing_size="md",
)

CUSTOM_CSS = """
.gradio-container {
    max-width: 1380px !important;
    margin: 0 auto !important;
}
.hero-banner {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 60%, #4338ca 100%);
    color: #ffffff;
    padding: 22px 28px;
    border-radius: 14px;
    margin-bottom: 14px;
    box-shadow: 0 8px 20px rgba(30, 27, 75, 0.14);
}
.hero-badge {
    display: inline-block;
    background: rgba(255, 255, 255, 0.16);
    color: #e0e7ff;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.6px;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}
.hero-title {
    margin: 0;
    font-size: 24px;
    font-weight: 700;
    color: #ffffff !important;
}
.hero-sub {
    margin: 6px 0 0 0;
    font-size: 14px;
    color: #c7d2fe;
}
.section-label {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: #475569;
    margin: 4px 0 6px 2px;
}
.metrics-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px;
    margin: 8px 0 12px 0;
}
.metric-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 12px 14px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
}
.metric-card.highlight {
    background: #ecfdf5;
    border-color: #a7f3d0;
}
.metric-title {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    color: #64748b;
    letter-spacing: 0.4px;
}
.metric-val {
    font-size: 18px;
    font-weight: 700;
    color: #0f172a;
    margin-top: 4px;
}
.metric-card.highlight .metric-val {
    color: #047857;
}
.metric-sub {
    font-size: 11.5px;
    color: #64748b;
    margin-top: 2px;
}
.meta-strip {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 8px;
    padding: 8px 12px;
    font-size: 13px;
    color: #334155;
    margin-bottom: 8px;
}
"""


def _render_empty_metrics():
    return """
    <div class="meta-strip">
        Upload a 30–60s <strong>.wav</strong> audio file on the left, adjust the FFT zoom if needed, and click <strong>Apply Selected Filter</strong>.
    </div>
    """


def _render_metrics_html(
    meta, actual_f, target_freq, m_before, m_after, red_pct, plot_path
):
    return f"""
    <div class="meta-strip">
        <strong>File:</strong> {meta['filename']}  | 
        <strong>Channels:</strong> {meta['channels']}  | 
        <strong>Saved Plot:</strong> <code>{plot_path}</code>
    </div>
    <div class="metrics-grid">
        <div class="metric-card">
            <div class="metric-title">Audio Specs</div>
            <div class="metric-val">{meta['duration']:.2f} s</div>
            <div class="metric-sub">{meta['fs']} Hz sampling rate</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Magnitude Before</div>
            <div class="metric-val">{m_before:.5f}</div>
            <div class="metric-sub">At {actual_f:.2f} Hz (target {target_freq} Hz)</div>
        </div>
        <div class="metric-card">
            <div class="metric-title">Magnitude After</div>
            <div class="metric-val">{m_after:.5f}</div>
            <div class="metric-sub">Post-filter FFT bin</div>
        </div>
        <div class="metric-card highlight">
            <div class="metric-title">Noise Reduction</div>
            <div class="metric-val">{red_pct:.2f}%</div>
            <div class="metric-sub">Target frequency attenuation</div>
        </div>
    </div>
    """


def update_family_controls(family: str):
    """Enable/disable rp and rs depending on selected filter family."""
    use_rp = family in ["Chebyshev Type I", "Elliptic"]
    use_rs = family in ["Chebyshev Type II", "Elliptic"]
    return gr.update(interactive=use_rp), gr.update(interactive=use_rs)


def update_type_controls(filter_type_label: str):
    """Enable/disable High Cutoff when BPF or BSF is selected."""
    needs_two = filter_type_label in ["Band-pass (BPF)", "Band-stop (BSF)"]
    low_label = "Low Cutoff (Hz)" if needs_two else "Cutoff Frequency (Hz)"
    return gr.update(label=low_label), gr.update(interactive=needs_two)


def apply_preset(preset_name: str):
    """Quick presets for live presentation demos."""
    if preset_name == "hum":
        return (
            "Band-stop (BSF)",
            4,
            gr.update(value=48.0, label="Low Cutoff (Hz)"),
            gr.update(value=52.0, interactive=True),
            50.0,
            500,
        )
    if preset_name == "hiss":
        return (
            "Low-pass (LPF)",
            4,
            gr.update(value=3500.0, label="Cutoff Frequency (Hz)"),
            gr.update(value=52.0, interactive=False),
            5000.0,
            8000,
        )
    return (
        "High-pass (HPF)",
        4,
        gr.update(value=120.0, label="Cutoff Frequency (Hz)"),
        gr.update(value=52.0, interactive=False),
        50.0,
        500,
    )


def run_single_filter(
    audio_path,
    family,
    filter_type_label,
    order,
    cutoff_low,
    cutoff_high,
    rp,
    rs,
    target_freq,
    max_freq_zoom,
):
    try:
        fs, mono_data, meta = load_and_preprocess_wav(audio_path)
        btype = BTYPE_MAP[filter_type_label]
        cutoff = (
            cutoff_low
            if btype in ["lowpass", "highpass"]
            else [cutoff_low, cutoff_high]
        )

        orig_mono_path = os.path.join("assets", "output", "original_mono.wav")
        save_wav(orig_mono_path, fs, mono_data)

        filtered_data = design_and_apply_filter(
            mono_data, fs, family, btype, order, cutoff, rp, rs
        )

        freqs, mag_before = compute_single_sided_fft(mono_data, fs)
        _, mag_after = compute_single_sided_fft(filtered_data, fs)

        actual_f, m_before, m_after, red_pct = measure_noise_reduction(
            freqs, mag_before, mag_after, target_freq
        )

        create_original_figure(
            fs,
            mono_data,
            freqs,
            mag_before,
            max_freq_plot=max_freq_zoom,
            target_freq=target_freq,
            save_path=os.path.join("plots", "original_waveform_fft.png"),
        )
        safe_name = family.lower().replace(" ", "_")
        plot_path = os.path.join(
            "plots", f"comparison_{safe_name}_order{int(order)}.png"
        )
        fig = create_comparison_figure(
            fs,
            mono_data,
            filtered_data,
            freqs,
            mag_before,
            mag_after,
            family,
            int(order),
            max_freq_plot=max_freq_zoom,
            target_freq=target_freq,
            save_path=plot_path,
        )

        out_path = os.path.join(
            "assets", "output", f"filtered_{safe_name}_order{int(order)}.wav"
        )
        save_wav(out_path, fs, filtered_data)

        metrics_html = _render_metrics_html(
            meta, actual_f, target_freq, m_before, m_after, red_pct, plot_path
        )
        return orig_mono_path, out_path, out_path, fig, metrics_html

    except Exception as e:
        raise gr.Error(str(e))


def run_all_four_families(
    audio_path,
    filter_type_label,
    order,
    cutoff_low,
    cutoff_high,
    rp,
    rs,
    target_freq,
    max_freq_zoom,
):
    try:
        fs, mono_data, _ = load_and_preprocess_wav(audio_path)
        btype = BTYPE_MAP[filter_type_label]
        cutoff = (
            cutoff_low
            if btype in ["lowpass", "highpass"]
            else [cutoff_low, cutoff_high]
        )

        freqs, mag_before = compute_single_sided_fft(mono_data, fs)
        family_mags = {}
        out_paths = []

        table_md = (
            "### Section 4.2 Noise Magnitude Reduction Table\n"
            "| Filter Family | Target Freq (Hz) | Magnitude Before | Magnitude After | Reduction (%) |\n"
            "|---|---|---|---|---|\n"
        )

        for fam in FAMILIES:
            filt_data = design_and_apply_filter(
                mono_data, fs, fam, btype, order, cutoff, rp, rs
            )
            _, mag_after = compute_single_sided_fft(filt_data, fs)
            family_mags[fam] = mag_after

            actual_f, m_b, m_a, red = measure_noise_reduction(
                freqs, mag_before, mag_after, target_freq
            )
            table_md += f"| {fam} | {actual_f:.2f} | {m_b:.6f} | {m_a:.6f} | **{red:.2f}%** |\n"

            safe_name = fam.lower().replace(" ", "_")
            wav_path = os.path.join(
                "assets", "output", f"filtered_{safe_name}.wav"
            )
            save_wav(wav_path, fs, filt_data)
            out_paths.append(wav_path)

            ind_fig = create_comparison_figure(
                fs,
                mono_data,
                filt_data,
                freqs,
                mag_before,
                mag_after,
                fam,
                int(order),
                max_freq_plot=max_freq_zoom,
                target_freq=target_freq,
                save_path=os.path.join(
                    "plots", f"4_1_{safe_name}_before_after.png"
                ),
            )
            plt.close(ind_fig)

        fig = create_four_families_figure(
            freqs,
            mag_before,
            family_mags,
            max_freq_plot=max_freq_zoom,
            target_freq=target_freq,
            save_path=os.path.join("plots", "4_2_all_4_families_fft.png"),
        )
        return (
            out_paths[0],
            out_paths[1],
            out_paths[2],
            out_paths[3],
            fig,
            table_md,
        )

    except Exception as e:
        raise gr.Error(str(e))


def run_order_experiment(
    audio_path,
    family,
    filter_type_label,
    cutoff_low,
    cutoff_high,
    rp,
    rs,
    target_freq,
    max_freq_zoom,
):
    try:
        fs, mono_data, _ = load_and_preprocess_wav(audio_path)
        btype = BTYPE_MAP[filter_type_label]
        cutoff = (
            cutoff_low
            if btype in ["lowpass", "highpass"]
            else [cutoff_low, cutoff_high]
        )

        freqs, mag_before = compute_single_sided_fft(mono_data, fs)
        orders = [2, 4, 6]
        order_mags = {}
        out_paths = []

        table_md = (
            f"### Section 4.4 Filter-Order Experiment ({family})\n"
            "| Filter Order | Target Freq (Hz) | Magnitude Before | Magnitude After | Reduction (%) |\n"
            "|---|---|---|---|---|\n"
        )

        for o in orders:
            filt_data = design_and_apply_filter(
                mono_data, fs, family, btype, o, cutoff, rp, rs
            )
            _, mag_after = compute_single_sided_fft(filt_data, fs)
            order_mags[o] = mag_after

            actual_f, m_b, m_a, red = measure_noise_reduction(
                freqs, mag_before, mag_after, target_freq
            )
            table_md += f"| Order {o} | {actual_f:.2f} | {m_b:.6f} | {m_a:.6f} | **{red:.2f}%** |\n"

            safe_name = family.lower().replace(" ", "_")
            wav_path = os.path.join(
                "assets", "output", f"exp_{safe_name}_order{o}.wav"
            )
            save_wav(wav_path, fs, filt_data)
            out_paths.append(wav_path)

        safe_fam = family.lower().replace(" ", "_")
        fig = create_order_experiment_figure(
            freqs,
            mag_before,
            order_mags,
            family,
            max_freq_plot=max_freq_zoom,
            target_freq=target_freq,
            save_path=os.path.join(
                "plots", f"4_4_order_experiment_{safe_fam}.png"
            ),
        )
        return out_paths[0], out_paths[1], out_paths[2], fig, table_md

    except Exception as e:
        raise gr.Error(str(e))


def build_gui():
    blocks_kwargs = {"title": "CSC567 Digital Audio Noise Reduction"}
    if "theme" in inspect.signature(gr.Blocks.__init__).parameters:
        blocks_kwargs["theme"] = APP_THEME
        blocks_kwargs["css"] = CUSTOM_CSS

    with gr.Blocks(**blocks_kwargs) as app:
        gr.HTML(
            """
            <div class="hero-banner">
                <div class="hero-badge">CSC567 • TEMPORAL MEDIA PROCESSING</div>
                <h1 class="hero-title">Digital Audio Noise Reduction Studio</h1>
                <p class="hero-sub">
                    Time-domain zero-phase filtering (Butterworth, Chebyshev I & II, Elliptic) with single-sided FFT spectral analysis.
                </p>
            </div>
            """
        )

        with gr.Row(equal_height=False):
            # LEFT SIDEBAR: Organized Control Containers
            with gr.Column(scale=1, min_width=340):
                gr.HTML('<div class="section-label">1. Audio Input</div>')
                with gr.Group():
                    audio_in = gr.Audio(
                        label="Upload WAV Recording (30–60s)",
                        type="filepath",
                    )

                gr.HTML('<div class="section-label">2. Filter Configuration</div>')
                with gr.Group():
                    family_dd = gr.Dropdown(
                        FAMILIES, value="Butterworth", label="Filter Family"
                    )
                    ftype_dd = gr.Dropdown(
                        list(BTYPE_MAP.keys()),
                        value="Band-stop (BSF)",
                        label="Filter Type",
                    )
                    order_sl = gr.Slider(
                        1, 12, value=4, step=1, label="Filter Order"
                    )

                gr.HTML(
                    '<div class="section-label">3. Frequency, Ripple & Zoom</div>'
                )
                with gr.Group():
                    with gr.Row():
                        c_low = gr.Number(value=48.0, label="Low Cutoff (Hz)")
                        c_high = gr.Number(value=52.0, label="High Cutoff (Hz)")
                    with gr.Row():
                        rp_num = gr.Number(
                            value=1.0,
                            label="Passband Ripple rp (dB)",
                            interactive=False,
                        )
                        rs_num = gr.Number(
                            value=40.0,
                            label="Stopband Atten. rs (dB)",
                            interactive=False,
                        )
                    target_hz = gr.Number(
                        value=50.0, label="Target Noise Frequency (Hz)"
                    )
                    max_freq_sl = gr.Slider(
                        minimum=100,
                        maximum=8000,
                        step=50,
                        value=500,
                        label="FFT Max Frequency Zoom (Hz)",
                    )

                gr.HTML('<div class="section-label">Quick Presets</div>')
                with gr.Row():
                    btn_hum = gr.Button("50 Hz Hum", size="sm")
                    btn_hiss = gr.Button("High Hiss", size="sm")
                    btn_rumble = gr.Button("Low Rumble", size="sm")

            # RIGHT WORKSPACE: Tabbed Analysis & Audio Playback
            with gr.Column(scale=2):
                with gr.Tabs():
                    with gr.Tab("Single Filter & Playback"):
                        apply_btn = gr.Button(
                            "Apply Selected Filter", variant="primary", size="lg"
                        )
                        metrics_html = gr.HTML(_render_empty_metrics())
                        with gr.Group():
                            with gr.Row():
                                orig_player = gr.Audio(
                                    label="Original Audio (Mono Reference)",
                                    type="filepath",
                                )
                                filt_player = gr.Audio(
                                    label="Filtered Audio Output",
                                    type="filepath",
                                )
                            file_out = gr.File(label="Download Filtered WAV")
                        plot_single = gr.Plot(
                            label="Before vs. After Time-Domain & FFT Spectrum"
                        )

                    with gr.Tab("Compare All 4 Families (Sec 4.1 & 4.2)"):
                        compare_all_btn = gr.Button(
                            "Run All 4 Filter Families & Generate Audio",
                            variant="primary",
                            size="lg",
                        )
                        table_all_md = gr.Markdown(
                            "Click the button above to compare Butterworth, Chebyshev I, Chebyshev II, and Elliptic filters."
                        )
                        with gr.Group():
                            with gr.Row():
                                aud_butter = gr.Audio(
                                    label="1. Butterworth", type="filepath"
                                )
                                aud_cheby1 = gr.Audio(
                                    label="2. Chebyshev Type I", type="filepath"
                                )
                            with gr.Row():
                                aud_cheby2 = gr.Audio(
                                    label="3. Chebyshev Type II", type="filepath"
                                )
                                aud_ellip = gr.Audio(
                                    label="4. Elliptic", type="filepath"
                                )
                        plot_all = gr.Plot(label="All 4 Families FFT Comparison")

                    with gr.Tab("Filter-Order Experiment (Sec 4.4)"):
                        order_exp_btn = gr.Button(
                            "Run Orders 2, 4 & 6 on Selected Family",
                            variant="primary",
                            size="lg",
                        )
                        table_order_md = gr.Markdown(
                            "Click the button above to compare Orders 2, 4, and 6 on the currently selected filter family."
                        )
                        with gr.Group():
                            with gr.Row():
                                aud_o2 = gr.Audio(label="Order 2", type="filepath")
                                aud_o4 = gr.Audio(label="Order 4", type="filepath")
                                aud_o6 = gr.Audio(label="Order 6", type="filepath")
                        plot_orders = gr.Plot(
                            label="Orders 2, 4, and 6 FFT Comparison"
                        )

        # Smart Dynamic Controls
        family_dd.change(
            fn=update_family_controls,
            inputs=[family_dd],
            outputs=[rp_num, rs_num],
        )
        ftype_dd.change(
            fn=update_type_controls,
            inputs=[ftype_dd],
            outputs=[c_low, c_high],
        )

        # Preset Buttons
        btn_hum.click(
            fn=lambda: apply_preset("hum"),
            outputs=[ftype_dd, order_sl, c_low, c_high, target_hz, max_freq_sl],
        )
        btn_hiss.click(
            fn=lambda: apply_preset("hiss"),
            outputs=[ftype_dd, order_sl, c_low, c_high, target_hz, max_freq_sl],
        )
        btn_rumble.click(
            fn=lambda: apply_preset("rumble"),
            outputs=[ftype_dd, order_sl, c_low, c_high, target_hz, max_freq_sl],
        )

        # Processing Buttons
        apply_btn.click(
            fn=run_single_filter,
            inputs=[
                audio_in,
                family_dd,
                ftype_dd,
                order_sl,
                c_low,
                c_high,
                rp_num,
                rs_num,
                target_hz,
                max_freq_sl,
            ],
            outputs=[
                orig_player,
                filt_player,
                file_out,
                plot_single,
                metrics_html,
            ],
        )

        compare_all_btn.click(
            fn=run_all_four_families,
            inputs=[
                audio_in,
                ftype_dd,
                order_sl,
                c_low,
                c_high,
                rp_num,
                rs_num,
                target_hz,
                max_freq_sl,
            ],
            outputs=[
                aud_butter,
                aud_cheby1,
                aud_cheby2,
                aud_ellip,
                plot_all,
                table_all_md,
            ],
        )

        order_exp_btn.click(
            fn=run_order_experiment,
            inputs=[
                audio_in,
                family_dd,
                ftype_dd,
                c_low,
                c_high,
                rp_num,
                rs_num,
                target_hz,
                max_freq_sl,
            ],
            outputs=[aud_o2, aud_o4, aud_o6, plot_orders, table_order_md],
        )

    return app