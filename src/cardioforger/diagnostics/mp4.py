"""The one FFmpeg raw-frame pipe contract and encoder probe for every MP4 writer."""

import shutil
import subprocess


def select_encoder(request, *, gpu=0):
    """Probe actual NVENC operation; listing a codec is insufficient."""
    executable = shutil.which("ffmpeg")
    if executable is None:
        raise RuntimeError("FFmpeg is required for MP4 export")
    if request == "software":
        return executable, "libx264", None
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=size=256x256:rate=1",
        "-frames:v",
        "1",
        "-c:v",
        "h264_nvenc",
        "-gpu",
        str(gpu),
        "-f",
        "null",
        "-",
    ]
    try:
        result = subprocess.run(command, capture_output=True, timeout=10, check=False)
        failure = (
            result.stderr.decode(errors="replace") or f"NVENC probe exited {result.returncode}"
            if result.returncode
            else None
        )
    except subprocess.TimeoutExpired:
        failure = "NVENC startup probe exceeded 10 seconds"
    if failure and request == "nvenc":
        raise RuntimeError("NVENC unavailable: " + failure)
    return executable, "libx264" if failure else "h264_nvenc", failure


def rawvideo_command(
    output,
    size,
    fps,
    *,
    executable="ffmpeg",
    codec="libx264",
    pixel_format="rgb24",
    codec_options=(),
    input_options=(),
    output_options=(),
):
    """One raw-frame pipe contract; callers own explicit codec and audio policies."""
    width, height = size
    return [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pixel_format",
        pixel_format,
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        *input_options,
        *([] if input_options else ["-an"]),
        "-c:v",
        codec,
        *codec_options,
        "-pix_fmt",
        "yuv420p",
        *output_options,
        "-movflags",
        "+faststart",
        str(output),
    ]
