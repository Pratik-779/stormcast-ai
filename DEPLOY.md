# Free deployment on Hugging Face Spaces

The repository is prepared as a free **Streamlit** Space.

## What works online

- Held-out test storm demo
- Upload sample (`.npz`, `.nc`, `.h5`)
- Saved telemetry history from `data/iot_buffer.csv`
- Model inference, maps, alert badge, and metrics

## What does not work online

Live MQTT from your home ESP32 cannot reach a free cloud Space. The **Live Hardware Node**
option will show the saved history, not fresh home readings.

## Deploy steps

1. Create a free account at https://huggingface.co if needed.
2. Create a token with **write** permission:
   https://huggingface.co/settings/tokens
3. Create a new Space:
   https://huggingface.co/new-space
   - Owner: your username
   - Space name: `stormcast-ai`
   - SDK: **Streamlit**
   - Visibility: **Public** or **Private**
4. In the Space, open **Files → Add file → Upload file** and upload all project files,
   or clone the Space repository and push this project into it.

If pushing with Git, use:

```bash
git remote add hf https://huggingface.co/spaces/<YOUR_USERNAME>/stormcast-ai
git push hf master
```

When asked for a password, use your Hugging Face **token** as the password.

Hugging Face will build the Space using:

- `README.md` front matter (Streamlit SDK + `app.py`)
- `setup.sh` (CPU-only PyTorch)
- `requirements.txt`

The first build can take several minutes because PyTorch is large.
