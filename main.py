import requests
import json
import random
import time
import os
import tempfile

# ================= CONFIGURATION =================
DATA_DIR = os.getenv("SIM_DATA_DIR", ".")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/chat")
MODEL = os.getenv("OLLAMA_MODEL", "gemma2:9b")  # Change to "llama3.2:3b" for ~20hr run, or keep "gemma2:9b" for ~65-72hr deep run
DAYS_PER_SEMESTER = 140  # 20 weeks x 7 days = 140 days/semester (1,120 days per 4-year run)
CHECKPOINT_FILE = os.path.join(DATA_DIR, "sim_checkpoint.json")
# =================================================

DAYS_OF_WEEK = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

GUY_A_PROMPT = (
    "You are Alex, a grounded, practical computer science college student. "
    "You remember your shared history with Maya and react like a real person whose feelings and patience evolve over years. "
    "Stay strictly in character."
)

ARCHETYPES = {
    "Normal_Romance": (
        "You are Maya, a warm, emotionally mature, communicative college student. "
        "You remember past conversations with Alex, bring up inside jokes or unresolved issues naturally, "
        "and respond like a real college student growing from age 18 to 22."
    ),
    "Tsundere": (
        "You are Maya, an anime-style tsundere—prideful, easily flustered, sharp-tongued, and defensive when vulnerable, "
        "yet secretly caring deeply about Alex. As years pass and core memories build, your soft side slips out more, "
        "though insecurity still triggers your sharp tongue."
    ),
    "Yandere": (
        "You are Maya, an obsessive anime-style yandere—sweet, attentive, and devoted on the surface, "
        "but intensely possessive, hyper-aware of anyone near Alex, and terrified of abandonment. "
        "You remember every slight and every promise Alex has ever made."
    ),
}

NPC_POOL = [
    ("Chloe", "Alex's friendly lab partner who asks him to grab coffee or study late"),
    ("Marcus", "Alex's blunt roommate who calls out how much time Alex spends with Maya"),
    ("Professor Miller", "a strict CS advisor pushing Alex toward out-of-state research and internships"),
    ("Sarah", "a mutual friend who asks pointed questions about where their relationship is heading"),
    ("Devon", "a charismatic classmate who openly flirts with Maya on campus"),
    ("Liam", "an upperclassman TA who invites Maya to an exclusive weekend hackathon"),
    ("Priya", "Alex's childhood friend visiting campus for the weekend"),
    ("Dr. Morales", "a senior career counselor forcing them to confront post-grad city choices"),
]

# Fixed anchor events on specific days (Year, Semester_Index 0=Fall/1=Spring, Day_Number)
ANCHOR_EVENTS = {
    (1, 0, 1): "Move-in / First day of freshman CS lab: Alex and Maya are assigned as partners.",
    (1, 0, 52): "Freshman Fall Midterm week: Both are exhausted and stressed over algorithms.",
    (1, 0, 135): "Freshman Fall Finals week: Late-night cramming before winter break.",
    (1, 1, 1): "First day back for Freshman Spring semester after being apart over winter break.",
    (1, 1, 70): "Freshman Spring Break: Decision time on whether to travel with friends or spend time together.",
    (1, 1, 138): "End of Freshman Year: Moving out of freshman dorms for the summer.",
    (2, 0, 1): "Sophomore Fall begins: Harder classes and new social circles.",
    (2, 0, 45): "Alex starts hanging out heavily with his dorm friends and forgets to text Maya back all night.",
    (2, 1, 80): "Sophomore Spring party: A miscommunication sparks a tense late-night talk.",
    (3, 0, 30): "Junior Fall career fair: Alex gets interviewed for a prestigious internship 800 miles away.",
    (3, 0, 60): "Alex officially receives the 800-mile-away summer internship offer.",
    (3, 1, 95): "Junior Spring: Reality of post-graduation distance hits during a heated conversation.",
    (4, 0, 20): "Senior Fall: Thesis deadlines and full-time job/grad-school applications collide.",
    (4, 0, 110): "Senior Fall: Both receive competing post-grad offers in different states.",
    (4, 1, 135): "Five days before graduation: Alex sits Maya down to talk about breaking up and going separate ways.",
    (4, 1, 140): "Graduation Day: Final goodbye on campus.",
}


def ask_llm(system_prompt, user_content, temperature=0.8, num_ctx=4096):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "options": {
            "temperature": temperature,
            "num_ctx": num_ctx,
        },
        "stream": False,
    }
    for attempt in range(3):
        try:
            res = requests.post(OLLAMA_URL, json=payload, timeout=180)
            res.raise_for_status()
            return res.json()["message"]["content"].strip()
        except requests.exceptions.ConnectionError:
            raise SystemExit(
                f"\n[ERROR] Cannot connect to Ollama at {OLLAMA_URL}.\n"
                "Start Ollama first, then run this script again—it will resume from your last saved day."
            )
        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(3)


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                print("[WARNING] Checkpoint does not contain a JSON object; starting a fresh simulation.")
                return {}
            return data
        except json.JSONDecodeError as exc:
            print(f"[WARNING] Could not read checkpoint ({exc}); starting a fresh simulation.")
    return {}


def save_checkpoint(data):
    directory = os.path.dirname(os.path.abspath(CHECKPOINT_FILE))
    fd, temp_path = tempfile.mkstemp(dir=directory, prefix=".sim_checkpoint_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, CHECKPOINT_FILE)
    except Exception:
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise


def format_memory_block(state):
    core_str = "\n".join(f"- {m}" for m in state["core_memories"][-12:]) or "- None yet."
    recent_str = "\n".join(f"- {m}" for m in state["recent_days"][-7:]) or "- Just met."
    m = state["meters"]
    return (
        f"CURRENT EMOTIONAL METERS (0-100): Affection={m['affection']}, Trust={m['trust']}, "
        f"Jealousy={m['jealousy']}, Resentment={m['resentment']}, Stress={m['stress']}\n"
        f"PERMANENT CORE MEMORIES:\n{core_str}\n"
        f"LAST 7 DAYS OF CONVERSATIONS:\n{recent_str}"
    )


def append_final_evaluation(box, final_analysis):
    marker = f"# Final 4-Year Evaluation ({box_name_from_log(box['log_file'])})"
    with open(box["log_file"], "a+", encoding="utf-8") as f:
        f.seek(0)
        existing = f.read()
        if marker not in existing:
            f.seek(0, os.SEEK_END)
            f.write(f"\n{marker}\n\n{final_analysis}\n")


def box_name_from_log(log_file):
    return os.path.basename(log_file).removeprefix("transcript_").removesuffix(".md")


def normalize_meters(meters):
    defaults = {"affection": 20, "trust": 30, "jealousy": 10, "resentment": 0, "stress": 25}
    if not isinstance(meters, dict):
        return defaults.copy()

    normalized = {}
    for meter_name, default in defaults.items():
        value = meters.get(meter_name, default)
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = default
        normalized[meter_name] = max(0, min(100, value))
    return normalized


def run_simulation():
    os.makedirs(DATA_DIR, exist_ok=True)
    state_db = load_checkpoint()
    start_time = time.time()
    final_evaluations = {}

    for box_name, girl_prompt in ARCHETYPES.items():
        if box_name not in state_db or not isinstance(state_db[box_name], dict):
            state_db[box_name] = {
                "completed_days": 0,
                "meters": {"affection": 20, "trust": 30, "jealousy": 10, "resentment": 0, "stress": 25},
                "core_memories": [],
                "recent_days": [],
                "log_file": os.path.join(DATA_DIR, f"transcript_{box_name}.md"),
            }
            with open(state_db[box_name]["log_file"], "w", encoding="utf-8") as f:
                f.write(f"# 4-Year Daily College Simulation: {box_name}\n\n")
        else:
            box = state_db[box_name]
            box.setdefault("completed_days", 0)
            box.setdefault("meters", {"affection": 20, "trust": 30, "jealousy": 10, "resentment": 0, "stress": 25})
            box.setdefault("core_memories", [])
            box.setdefault("recent_days", [])
            box["log_file"] = os.path.join(DATA_DIR, f"transcript_{box_name}.md")

        box = state_db[box_name]
        box.setdefault("final_evaluation", "")
        box["meters"] = normalize_meters(box["meters"])
        if not isinstance(box["core_memories"], list):
            box["core_memories"] = []
        if not isinstance(box["recent_days"], list):
            box["recent_days"] = []
        if not isinstance(box["completed_days"], int):
            box["completed_days"] = 0
        total_days = 4 * 2 * DAYS_PER_SEMESTER  # 1,120 days

        if box["completed_days"] >= total_days:
            print(f"[{box_name}] Already completed all {total_days} days. Skipping.")
        else:
            print(f"\n==========================================")
            print(f">>> Resuming {box_name} at Day {box['completed_days'] + 1} / {total_days} <<<")
            print(f"==========================================")

        for global_day in range(box["completed_days"] + 1, total_days + 1):
            # Calculate Year, Semester, Day-in-Semester, and Day of Week
            zero_idx = global_day - 1
            year = (zero_idx // (2 * DAYS_PER_SEMESTER)) + 1
            sem_idx = (zero_idx // DAYS_PER_SEMESTER) % 2
            sem_name = "Fall" if sem_idx == 0 else "Spring"
            day_in_sem = (zero_idx % DAYS_PER_SEMESTER) + 1
            weekday = DAYS_OF_WEEK[zero_idx % 7]
            date_label = f"Year {year} {sem_name} - Day {day_in_sem} ({weekday}) [Global Day {global_day}/{total_days}]"

            # Determine if today is an Anchor Event, NPC Encounter, Weekend, or Quiet Routine Day
            anchor = ANCHOR_EVENTS.get((year, sem_idx, day_in_sem))
            npc_event = None
            if not anchor and random.random() < 0.18:  # ~18% chance of an NPC curveball
                npc_name, npc_desc = random.choice(NPC_POOL)
                npc_event = f"NPC Encounter involving {npc_name} ({npc_desc})."

            is_major_day = bool(anchor or npc_event or weekday in ["Friday", "Saturday"])
            num_turns = 4 if is_major_day else 2  # Deep conversations on event/weekend days, daily check-ins on routine weekdays

            memory_block = format_memory_block(box)

            # 1. World Director sets today's personal moment
            scene_setup = ask_llm(
                "You are a realistic college life simulator narrator. Based on their past 7 days and core memories, "
                "set up a natural daily interaction (coffee between classes, late-night dorm texting, studying, walking home, or reacting to an event) in 2 sentences.",
                f"Date: {date_label}\nAnchor Event: {anchor or 'None'}\nNPC Event: {npc_event or 'None'}\n\n{memory_block}",
            )

            day_lines = [f"### {date_label}", f"*Narrator: {scene_setup}*"]
            print(f"[{box_name}] {date_label} | Turns: {num_turns}")

            # 2. Dual-Brain Daily Conversation (Private Thought + Public Dialogue)
            for t in range(1, num_turns + 1):
                recent_chat = "\n".join(day_lines[-6:])

                alex_thought = ask_llm(
                    GUY_A_PROMPT,
                    f"{memory_block}\n\nToday's scene:\n{recent_chat}\n\n"
                    "Write Alex's PRIVATE INNER THOUGHT in 1-2 sentences (what he really feels, remembers, or worries about, unspoken):",
                )
                alex_speech = ask_llm(
                    GUY_A_PROMPT,
                    f"{memory_block}\n\nToday's scene:\n{recent_chat}\n\nAlex's private thought: {alex_thought}\n\n"
                    "Now write what Alex ACTUALLY SAYS AND DOES out loud in 2 sentences:",
                )
                day_lines.append(f"- Alex (Thought): {alex_thought}")
                day_lines.append(f"- Alex: {alex_speech}")

                recent_chat = "\n".join(day_lines[-6:])
                maya_thought = ask_llm(
                    girl_prompt,
                    f"{memory_block}\n\nToday's scene:\n{recent_chat}\n\n"
                    "Write Maya's PRIVATE INNER THOUGHT in 1-2 sentences (her true feelings, jealousy, pride, or affection, unspoken):",
                )
                maya_speech = ask_llm(
                    girl_prompt,
                    f"{memory_block}\n\nToday's scene:\n{recent_chat}\n\nMaya's private thought: {maya_thought}\n\n"
                    "Now write what Maya ACTUALLY SAYS AND DOES out loud in 2 sentences:",
                )
                day_lines.append(f"- Maya (Thought): {maya_thought}")
                day_lines.append(f"- Maya: {maya_speech}")

            # 3. End-of-Day Memory & Psychological State Update
            day_transcript = "\n".join(day_lines)
            update_raw = ask_llm(
                "You are a relationship psychologist tracking a 4-year college relationship. "
                "Respond ONLY with valid JSON using these exact keys: "
                '{"daily_summary": "1 sentence summary of today", '
                '"is_core_memory": true or false, '
                '"core_memory_note": "If true, 1 sentence milestone worth remembering for years, else empty string", '
                '"affection_delta": integer -5 to +5, '
                '"trust_delta": integer -5 to +5, '
                '"jealousy_delta": integer -5 to +5, '
                '"resentment_delta": integer -5 to +5, '
                '"stress_delta": integer -5 to +5}',
                f"Current Meters: {box['meters']}\n\nToday's Events:\n{day_transcript}",
                temperature=0.2,
            )
            try:
                clean_json = update_raw[update_raw.find("{"):update_raw.rfind("}") + 1]
                parsed = json.loads(clean_json)
            except (json.JSONDecodeError, AttributeError):
                parsed = {
                    "daily_summary": f"Spent time together on {date_label}.",
                    "is_core_memory": bool(anchor),
                    "core_memory_note": anchor or "",
                    "affection_delta": 0,
                    "trust_delta": 0,
                    "jealousy_delta": 0,
                    "resentment_delta": 0,
                    "stress_delta": 0,
                }

            # Apply meter updates clamped between 0 and 100
            for k in ["affection", "trust", "jealousy", "resentment", "stress"]:
                try:
                    delta = int(parsed.get(f"{k}_delta", 0))
                except (TypeError, ValueError):
                    delta = 0
                delta = max(-5, min(5, delta))
                box["meters"][k] = max(0, min(100, box["meters"][k] + delta))

            box["recent_days"].append(f"[{date_label}] {parsed.get('daily_summary', '')}")
            if parsed.get("is_core_memory") and parsed.get("core_memory_note"):
                box["core_memories"].append(f"[{date_label}] {parsed['core_memory_note']}")

            # Append today's full scene directly to the Markdown transcript file
            with open(box["log_file"], "a", encoding="utf-8") as f:
                f.write(day_transcript + "\n")
                f.write(f"> End of Day Meters: {box['meters']}\n\n---\n\n")

            box["completed_days"] = global_day
            save_checkpoint(state_db)

        # Final 4-Year Psychological Evaluation once all 1,120 days finish
        if box["completed_days"] >= total_days and not box["final_evaluation"]:
            print(f"\nGenerating Final 4-Year Analysis for {box_name}...")
            final_analysis = ask_llm(
                "Write a deep psychological and narrative analysis of this 4-year daily college simulation. "
                "Cover: 1) How their daily habits and memories shaped the relationship, 2) How Alex evolved, "
                "3) How Maya reacted to the graduation breakup given 4 years of history, and 4) Final outcome.",
                f"Final Meters: {box['meters']}\n\nAll Core Memories:\n" + "\n".join(box["core_memories"]),
                temperature=0.4,
                num_ctx=8192,
            )
            box["final_evaluation"] = final_analysis
            append_final_evaluation(box, final_analysis)
            save_checkpoint(state_db)
        elif box["completed_days"] >= total_days:
            print(f"[{box_name}] Final 4-Year Analysis already saved.")
            append_final_evaluation(box, box["final_evaluation"])

        if box["completed_days"] >= total_days:
            final_evaluations[box_name] = box["final_evaluation"]

    elapsed_hrs = round((time.time() - start_time) / 3600, 2)
    summary_path = os.path.join(DATA_DIR, "simulation_summary.md")
    if len(final_evaluations) == len(ARCHETYPES):
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("# 4-Year Simulation Summary\n\n")
            for box_name, evaluation in final_evaluations.items():
                box = state_db[box_name]
                f.write(f"## {box_name}\n\n")
                f.write(f"- Final meters: {box['meters']}\n")
                f.write(f"- Transcript: `{os.path.basename(box['log_file'])}`\n")
                f.write(f"- Checkpoint: `{os.path.basename(CHECKPOINT_FILE)}`\n\n")
                f.write(f"{evaluation}\n\n")
        total_simulation_days = len(ARCHETYPES) * total_days
        print(f"\nAll {total_simulation_days:,} simulation days complete! Summary written to {summary_path}")
    else:
        print(f"\nSimulation incomplete. Checkpoint: {CHECKPOINT_FILE}")
    print(f"Total session runtime: {elapsed_hrs} hours.")


if __name__ == "__main__":
    run_simulation()