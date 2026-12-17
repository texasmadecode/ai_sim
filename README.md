# ai_sim

A Vertex AI-powered simulation that follows Alex and three versions of Maya through four college years. It tracks relationship health, individual goals, unresolved issues, and recurring supporting characters while saving resumable progress.

## Vertex AI setup

1. In Google Cloud Console, open **Vertex AI Model Garden**, select and enable a serverless MaaS model such as `deepseek/deepseek-v3.1-maas` or a supported Llama 4 model, and accept any model-specific terms. Ensure Vertex AI API is enabled and your account has permission to use the selected model.
2. Install the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install), then create Application Default Credentials:

   ```bash
   gcloud auth application-default login
   ```

3. Set your project and desired model configuration:

   ```bash
   export GCP_PROJECT="your-google-cloud-project-id"
   export GCP_REGION="us-west2"  # Use "global" for the global endpoint when supported by the model.
   export VERTEX_MODEL="deepseek/deepseek-v3.1-maas"
   ```

4. Install dependencies and run:

   ```bash
   python -m pip install -r requirements.txt
   python main.py
   ```

   For a quick end-to-end check before the full run, set `DAYS_PER_SEMESTER=1`:

   ```bash
   DAYS_PER_SEMESTER=1 python main.py
   ```

   The default is 140 days per semester. Restore that default for a full simulation.

The script automatically refreshes ADC OAuth tokens during long runs. It resumes from `sim_checkpoint.json`; Markdown transcripts are written to `transcript_Normal_Romance.md`, `transcript_Tsundere.md`, and `transcript_Yandere.md`.

The simulation includes a larger recurring campus cast, personal goals, relationship status, and separate meters for affection, trust, jealousy, resentment, stress, communication, conflict repair, and autonomy. Ordinary weekdays use one exchange; event and weekend days use three. Each exchange returns both characters' private thoughts and spoken lines in one structured model call: routine days drop from 10 model calls to 3, and event days from 18 to 5. Semester chapters and final reports add a small number of end-of-run calls.

At the end, `simulation_summary.md` begins with a quick comparison of all three Maya archetypes, then gives each one a detailed, novel-like retrospective. The individual transcripts also receive a quick and detailed final report. Semester chapters are generated from the recorded daily events so the long retrospective has a chronological evidence trail.

## Docker

Docker is optional. The Compose setup runs the simulation against Vertex AI and writes output to `./output` on the host. First complete the Vertex AI setup above, then set the ADC file path:

```bash
export GOOGLE_APPLICATION_CREDENTIALS_FILE="$HOME/.config/gcloud/application_default_credentials.json"
```

Build and run locally (Compose reads the GCP project, region, model, and semester length from your environment):

```bash
docker compose up --build
```

Pull and run a prebuilt application image instead:

```bash
AI_SIM_IMAGE=ghcr.io/OWNER/ai-sim:TAG \
GOOGLE_APPLICATION_CREDENTIALS_FILE="$HOME/.config/gcloud/application_default_credentials.json" \
docker compose -f docker-compose.prebuilt.yml up
```

Or run the image directly:

```bash
docker run --rm \
  -e GCP_PROJECT -e GCP_REGION -e VERTEX_MODEL \
  -e GOOGLE_APPLICATION_CREDENTIALS=/root/.config/gcloud/application_default_credentials.json \
  -v "$HOME/.config/gcloud/application_default_credentials.json:/root/.config/gcloud/application_default_credentials.json:ro" \
  -v "$(pwd)/output:/data" \
  ghcr.io/OWNER/ai-sim:TAG
```

The output directory contains:

- `sim_checkpoint.json` for resumable progress
- `transcript_Normal_Romance.md`
- `transcript_Tsundere.md`
- `transcript_Yandere.md`
- `simulation_summary.md` with the final meters and all three final analyses

These files are available on the host as soon as they are written and remain after the container stops.

## Testing

Run the local test suite with:

```bash
python -m unittest discover -s tests -v
```

GitHub Actions runs the tests on every push and pull request. It also compiles the Python files, builds the Docker image, validates both Compose configurations, and runs the tests inside the built image. Tests mock Google ADC and Vertex AI HTTP requests; no live Google Cloud credentials are needed in CI.
