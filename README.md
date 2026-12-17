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