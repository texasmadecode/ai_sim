# ai_sim

A local Ollama-powered simulation that generates a 4-year, day-by-day conversation for three relationship archetypes and saves progress to `sim_checkpoint.json`.

## Requirements

- Python 3.9+
- [Ollama](https://ollama.com/) running on `http://localhost:11434`
- The configured model pulled locally (default: `gemma2:9b`)

Install the Python dependency:

```bash
pip install -r requirements.txt
ollama pull gemma2:9b
```

Start Ollama, then run:

```bash
python main.py
```

The script resumes automatically from `sim_checkpoint.json`. Markdown transcripts are written to `transcript_Normal_Romance.md`, `transcript_Tsundere.md`, and `transcript_Yandere.md`.

## Docker

Docker is optional. The Compose setup runs Ollama, downloads the configured model, runs the simulation, and writes output to `./output` on the host.

Build and run locally:

```bash
docker compose up --build
```

Pull and run a prebuilt application image instead:

```bash
docker run --rm \
  --network host \
  -e OLLAMA_URL=http://127.0.0.1:11434/api/chat \
  -v "$(pwd)/output:/data" \
  ghcr.io/OWNER/ai-sim:TAG
```

To run the prebuilt image together with Ollama using Compose:

```bash
AI_SIM_IMAGE=ghcr.io/OWNER/ai-sim:TAG docker compose -f docker-compose.prebuilt.yml up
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

GitHub Actions runs the tests on every push and pull request. It also compiles the Python files, builds the Docker image, validates both Compose configurations, and runs the tests inside the built image.
