# ai_sim

A local Ollama-powered simulation that follows Alex and three versions of Maya through four college years. It tracks relationship health, individual goals, unresolved issues, and recurring supporting characters while saving resumable progress.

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

The simulation includes a larger recurring campus cast, personal goals, relationship status, and separate meters for affection, trust, jealousy, resentment, stress, communication, conflict repair, and autonomy. Ordinary weekdays use one exchange; event and weekend days use three. Each exchange returns both characters' private thoughts and spoken lines in one structured model call: routine days drop from 10 model calls to 3, and event days from 18 to 5. Semester chapters and final reports add a small number of end-of-run calls.

At the end, `simulation_summary.md` begins with a quick comparison of all three Maya archetypes, then gives each one a detailed, novel-like retrospective. The individual transcripts also receive a quick and detailed final report. Semester chapters are generated from the recorded daily events so the long retrospective has a chronological evidence trail.

## Docker

Docker is optional. The Compose setup runs Ollama, downloads the configured model, runs the simulation, and writes output to `./output` on the host. Since the simulation is sequential, Compose limits Ollama to one loaded model and one parallel request to avoid unnecessary model-memory use.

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
