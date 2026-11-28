import streamlit as st
import io
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from pathlib import Path


# Page configuration
st.set_page_config(
    page_title="Voice Activity Detection System",
    page_icon="🎙️",
    layout="wide"
)
# Load Custom CSS

css_file = Path(__file__).parent / "style.css"

with open(css_file, encoding="utf-8") as f:
    css = f.read()

st.markdown(
    f"<style>{css}</style>",
    unsafe_allow_html=True
)

# Main heading
st.title("🎙️ Voice Activity Detection System")

# Description
st.write(
    "A Python-based application to detect speech "
    "and silence from microphone recordings."
)

# Information
st.info("Welcome! Record your voice to start audio analysis.")

# Section heading
st.subheader("Microphone Recording")

st.write("Click the button below to record your voice.")
# Microphone recording section

st.subheader("Record Your Voice")

audio_file = st.audio_input("Click here to record your voice")

if audio_file is not None:

    st.success("Recording completed successfully!")

    # Play recorded audio
    st.audio(audio_file)

    # Read recorded audio
    audio_data = audio_file.getvalue()

    audio, sample_rate = sf.read(io.BytesIO(audio_data))

    # Convert stereo audio into mono
    if audio.ndim == 2:
        audio = np.mean(audio, axis=1)

    # Calculate audio information
    duration = len(audio) / sample_rate

    st.subheader("Audio Information")

    st.write("Sampling Rate:", sample_rate, "Hz")
    st.write("Total Samples:", len(audio))
    st.write("Duration:", round(duration, 2), "seconds")
        # Generate time axis
    time = np.arange(len(audio)) / sample_rate

    # Plot waveform
    st.subheader("Audio Waveform")

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(time, audio)

    ax.set_xlabel("Time (Seconds)")
    ax.set_ylabel("Amplitude")
    ax.set_title("Recorded Audio Waveform")

    ax.grid(True)

    st.pyplot(fig)
        # Short-Time Energy (RMS) Calculation

    frame_size = int(0.025 * sample_rate)
    hop_size = int(0.010 * sample_rate)

    rms_values = []
    rms_time = []

    for start in range(0, len(audio) - frame_size + 1, hop_size):

        frame = audio[start:start + frame_size]

        rms = np.sqrt(np.mean(frame ** 2))

        rms_values.append(rms)

        rms_time.append((start + frame_size / 2) / sample_rate)

            # Zero Crossing Rate Calculation

    zcr_values = []

    for start in range(0, len(audio) - frame_size + 1, hop_size):

        frame = audio[start:start + frame_size]

        zero_crossings = np.sum(np.abs(np.diff(np.sign(frame))))

        zcr = zero_crossings / (2 * len(frame))

        zcr_values.append(zcr)

    # Display ZCR Information

    st.subheader("Zero Crossing Rate (ZCR)")

    st.write("Average ZCR:", round(np.mean(zcr_values), 4))
    st.write("Maximum ZCR:", round(np.max(zcr_values), 4))
    st.write("Minimum ZCR:", round(np.min(zcr_values), 4))

    # Display RMS information
    st.subheader("Short-Time Energy (RMS)")

    st.write("Frame Duration: 25 milliseconds")
    st.write("Frame Shift: 10 milliseconds")
    st.write("Total Frames:", len(rms_values))
        # Plot RMS Energy Graph

    st.subheader("RMS Energy Graph")

    fig2, ax2 = plt.subplots(figsize=(12, 4))

    ax2.plot(rms_time, rms_values)

    ax2.set_xlabel("Time (Seconds)")
    ax2.set_ylabel("RMS Energy")
    ax2.set_title("Short-Time RMS Energy")

    ax2.grid(True)

    st.pyplot(fig2) #1
        # Plot ZCR Graph

    st.subheader("Zero Crossing Rate Graph")

    fig4, ax4 = plt.subplots(figsize=(12, 4))

    ax4.plot(rms_time, zcr_values, color="orange")

    ax4.set_xlabel("Time (Seconds)")
    ax4.set_ylabel("Zero Crossing Rate")
    ax4.set_title("Short-Time Zero Crossing Rate")

    ax4.grid(True)

    st.pyplot(fig4)
        # Spectrogram Visualization

    st.subheader("Audio Spectrogram")

    fig5, ax5 = plt.subplots(figsize=(12, 5))

    spectrogram = ax5.specgram(
        audio,
        NFFT=1024,
        Fs=sample_rate,
        noverlap=512,
        cmap="magma"
    )

    ax5.set_xlabel("Time (Seconds)")
    ax5.set_ylabel("Frequency (Hz)")
    ax5.set_title("Speech Signal Spectrogram")

    fig5.colorbar(spectrogram[3], ax=ax5, label="Intensity (dB)")

    st.pyplot(fig5)
        # Speech and Silence Detection

    threshold = st.slider(
        "Adjust Speech Detection Threshold",
        min_value=0.001,
        max_value=0.100,
        value=0.020,
        step=0.001
    )

    speech_frames = np.array(rms_values) > threshold

    st.subheader("Speech and Silence Detection")

    st.write("Threshold Value:", threshold)

    speech_count = np.sum(speech_frames)
    silence_count = len(speech_frames) - speech_count

    st.write("Speech Frames:", speech_count)
    st.write("Silence Frames:", silence_count)

    if speech_count > 0:
        st.success("Speech Detected!")
    else:
        st.warning("No Speech Detected!") #2
    # Speech and Silence Visualization

    st.subheader("Speech and Silence Detection Graph")

    rms_array = np.array(rms_values)
    time_array = np.array(rms_time)

    fig3, ax3 = plt.subplots(figsize=(12, 4))

    # Plot speech frames
    ax3.scatter(
        time_array[speech_frames],
        rms_array[speech_frames],
        color="green",
        s=12,
        label="Speech"
    )

    # Plot silence frames
    ax3.scatter(
        time_array[~speech_frames],
        rms_array[~speech_frames],
        color="red",
        s=12,
        label="Silence"
    )

    # Plot threshold line
    ax3.axhline(
        y=threshold,
        color="blue",
        linestyle="--",
        label="Threshold"
    )

    ax3.set_xlabel("Time (Seconds)")
    ax3.set_ylabel("RMS Energy")
    ax3.set_title("Speech and Silence Detection")

    ax3.legend()
    ax3.grid(True)

    st.pyplot(fig3) #3
        # Calculate Speech and Silence Duration

    frame_duration = hop_size / sample_rate

    speech_duration = speech_count * frame_duration
    silence_duration = silence_count * frame_duration

    st.subheader("Speech and Silence Duration")

    st.write("Speech Duration:", round(speech_duration, 2), "seconds")
    st.write("Silence Duration:", round(silence_duration, 2), "seconds")
    st.write("Total Analyzed Duration:", round(speech_duration + silence_duration, 2), "seconds") #4
        # Calculate Speech and Silence Percentage

    total_analyzed_duration = speech_duration + silence_duration

    speech_percentage = (speech_duration / total_analyzed_duration) * 100

    silence_percentage = (silence_duration / total_analyzed_duration) * 100

    st.subheader("Speech and Silence Percentage")

    st.write("Speech Percentage:", round(speech_percentage, 2), "%")

    st.write("Silence Percentage:", round(silence_percentage, 2), "%")


    # Professional Dashboard

    st.divider()

    st.subheader("📊 Audio Analysis Dashboard")

    # First Row - Main Metrics

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Recording Duration",
            f"{duration:.2f} s"
        )

    with col2:
        st.metric(
            "Speech Duration",
            f"{speech_duration:.2f} s"
        )

    with col3:
        st.metric(
            "Silence Duration",
            f"{silence_duration:.2f} s"
        )

    with col4:
        st.metric(
            "Detection Threshold",
            f"{threshold:.3f}"
        )

    # Second Row - Percentages

    st.divider()

    col5, col6 = st.columns(2)

    with col5:
        st.metric(
            "Speech Percentage",
            f"{speech_percentage:.2f}%"
        )

    with col6:
        st.metric(
            "Silence Percentage",
            f"{silence_percentage:.2f}%"
        )
