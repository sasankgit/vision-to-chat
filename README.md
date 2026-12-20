# Vision to Chat

Vision to Chat turns short English phrases into text using your webcam and a pretrained, visual-only [Auto-AVSR model](https://github.com/mpc001/auto_avsr). It processes frames locally with MediaPipe and PyTorch. The app uses no microphone, cloud API, or external LLM. Live frames stay in memory and recognized text appears in the preview and terminal.

## Run on Windows

If the workspace already has a working `.venv` and model files, launch from PowerShell in this directory.

```powershell
.\.venv\Scripts\python.exe app.py
```

For a fresh installation, use 64-bit Python 3.11. Create a virtual environment using that interpreter, install PyTorch and the app dependencies, then download the model files. The checkpoint download is about 1 GB.

```powershell
# Use the Python 3.11 executable if the Windows py launcher is unavailable.
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.7.1 torchvision==0.22.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe setup_models.py
.\.venv\Scripts\python.exe app.py
```

The commands above install CPU PyTorch. The app selects CUDA automatically if your installed PyTorch supports it and a compatible GPU is available.

## Use the app

- Face the camera in good light and say or mouth a short phrase. Pause briefly to let the app send it to the model. The text arrives once the phrase has been decoded.
- Press **Space** to start and again to submit a phrase manually. Press **A** to toggle automatic phrase capture, **C** to clear the on-screen transcript, and **Q** or **Esc** to quit.
- Use `--camera 1` to select a different webcam, `--manual` to start with auto capture off, or `--pause 1.0` for longer pauses between words. If automatic capture rarely starts, try `--motion 0.012`.
- Use `--check` to load the model and tracker without opening a camera, or `--video path\to\clip.mp4` to test a saved clip shorter than 15 seconds. The app reads only the clip’s video frames.

Lip movements can look the same across different words. Expect mistakes, especially with short utterances, side angles, or low light. CPU decoding time varies by machine and phrase length.
