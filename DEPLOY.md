# Free deployment on Streamlit Community Cloud

The Streamlit Community Cloud free tier can host public apps directly from GitHub.

## What works online

- Held-out test storm demo
- Upload sample (`.npz`, `.nc`, `.h5`)
- Saved telemetry history from `data/iot_buffer.csv`
- Model inference, forecast maps, alert badge, and metrics

## What does not work online

A free cloud server cannot receive MQTT from your home ESP32. The **Live Hardware Node**
option will show the saved history, not fresh home readings.

## Deploy steps

1. Open https://streamlit.io/cloud
2. Sign in with **GitHub**.
3. Click **New app**.
4. Select:
   - Repository: `Pratik-779/stormcast-ai`
   - Branch: `master`
   - Main file path: `app.py`
5. Leave the default subdomain or choose one, for example `stormcast-ai`.
6. Click **Deploy**.

The deployment uses:

- `requirements.txt` — CPU-only PyTorch plus app dependencies
- `.python-version` — Python 3.12
- `checkpoints/best_model.pt` — trained model included in the repo
- `data/iot_buffer.csv` — saved telemetry snapshot

The first build may take several minutes because PyTorch and Streamlit are large.

After deployment, the URL will look like:

```text
https://stormcast-ai.streamlit.app
```

If the build fails, open the app's logs and share the error.
