import requests
import json
import random
import time
import os
import tempfile
import google.auth
from google.auth.transport.requests import Request as GoogleAuthRequest

# ================= CONFIGURATION =================
DATA_DIR = os.getenv("SIM_DATA_DIR", ".")
GCP_PROJECT = os.getenv("GCP_PROJECT", "")
GCP_REGION = os.getenv("GCP_REGION", "us-west2")
MODEL = os.getenv("VERTEX_MODEL", "deepseek/deepseek-v3.1-maas")
DAYS_PER_SEMESTER = int(os.getenv("DAYS_PER_SEMESTER", "140"))
CHECKPOINT_FILE = os.path.join(DATA_DIR, "sim_checkpoint.json")
# =================================================

_credentials = None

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
    ("Chloe", "Alex's friendly lab partner balancing a demanding course load and a new campus job"),
    ("Marcus", "Alex's blunt roommate who values independence and calls him out when he avoids hard talks"),
    ("Professor Miller", "a strict CS advisor offering Alex a research opportunity far from campus"),
    ("Sarah", "a mutual friend who is navigating a new relationship and asks thoughtful questions"),
    ("Devon", "a charismatic classmate who openly flirts with Maya but respects a clear boundary"),
    ("Liam", "an upperclassman TA who invites Maya to an exclusive weekend hackathon"),
    ("Priya", "Alex's childhood friend whose visit brings old family stories and changed expectations"),
    ("Dr. Morales", "a career counselor helping them compare post-graduation choices without choosing for them"),
    ("Nina", "Maya's theater friend whose rehearsals and opening night compete with study plans"),
    ("Ethan", "a teammate on Alex's project who is reliable but under pressure at home"),
    ("Jordan", "a resident assistant mediating a noisy-floor dispute that strains everyone's patience"),
    ("Avery", "a campus journalist interviewing students about housing costs and life after graduation"),
    ("Rosa", "Maya's cousin who visits and challenges her to make plans independent of Alex"),
    ("Ben", "a former high-school friend who reconnects with Alex and notices how much he has changed"),
    ("Talia", "a student-club organizer asking them to help with an event on a week they are both busy"),
    ("Professor Chen", "a thoughtful writing instructor who gives Maya a chance to present her work"),
    ("Noah", "a new friend in their circle who is dealing with homesickness and needs practical support"),
    ("Imani", "a peer mentor who helps students discuss boundaries, burnout, and asking for support"),
    ("Gabriel", "a graduating senior whose job search makes the future feel suddenly close"),
    ("Leah", "a friend planning a low-key birthday gathering that exposes mismatched assumptions"),
]

METER_DEFAULTS = {
    "affection": 20,
    "trust": 30,
    "jealousy": 10,
    "resentment": 0,
    "stress": 25,
    "communication": 35,
    "conflict_repair": 25,
    "autonomy": 35,
}

INITIAL_GOALS = {
    "Alex": ["Become confident in computer science", "Learn to make difficult conversations less avoidable"],
    "Maya": ["Find a creative community on campus", "Build a future around her own ambitions"],
}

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


def vertex_endpoint():
    if GCP_REGION == "global":
        host = "aiplatform.googleapis.com"
    else:
        host = f"{GCP_REGION}-aiplatform.googleapis.com"
    return (
        f"https://{host}/v1/projects/{GCP_PROJECT}/locations/{GCP_REGION}"
        "/endpoints/openapi/chat/completions"
    )


def get_vertex_access_token():
    global _credentials
    if _credentials is None:
        _credentials, _ = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    if not _credentials.valid:
        _credentials.refresh(GoogleAuthRequest())
    return _credentials.token


def ask_llm(system_prompt, user_content, temperature=0.8, num_ctx=4096, json_mode=False, timeout=300):
    if not GCP_PROJECT:
        raise ValueError("Set GCP_PROJECT to your Google Cloud project ID before starting the simulation.")

    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": temperature,
        "max_tokens": 4096,
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    for attempt in range(3):
        try:
            headers = {
                "Authorization": f"Bearer {get_vertex_access_token()}",
                "Content-Type": "application/json",
            }
            res = requests.post(vertex_endpoint(), json=payload, headers=headers, timeout=timeout)
            res.raise_for_status()
            content = res.json()["choices"][0]["message"]["content"].strip()
            if json_mode:
                parse_model_json(content)
            return content
        except requests.exceptions.ConnectionError:
            raise SystemExit(
                f"\n[ERROR] Cannot connect to Vertex AI at {vertex_endpoint()}.\n"
                "Check network access and your Vertex AI project/region configuration; "
                "the simulation will resume from its last saved day."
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
    threads = "\n".join(f"- {thread}" for thread in state["open_threads"][-8:]) or "- No unresolved threads."
    goals = "\n".join(
        f"- {person}: {', '.join(items)}"
        for person, items in state["personal_goals"].items()
    )
    cast = "\n".join(
        f"- {name}: {details['relationship']} (seen {details['encounters']} time(s))"
        for name, details in state["cast_relationships"].items()
    ) or "- No recurring supporting characters yet."
    return (
        f"RELATIONSHIP STATUS: {state['relationship_status']}\n"
        f"RELATIONSHIP METERS (0-100): "
        + ", ".join(f"{key.replace('_', ' ').title()}={value}" for key, value in m.items())
        + "\n"
        f"PERMANENT CORE MEMORIES:\n{core_str}\n"
        f"RECENT DAILY HISTORY:\n{recent_str}\n"
        f"UNRESOLVED THREADS (resolve, develop, or deliberately leave open):\n{threads}\n"
        f"INDIVIDUAL GOALS:\n{goals}\n"
        f"SUPPORTING CAST RELATIONSHIPS:\n{cast}"
    )


def append_final_evaluation(box, report):
    marker = "## Detailed four-year narrative"
    with open(box["log_file"], "a+", encoding="utf-8") as f:
        f.seek(0)
        existing = f.read()
        if marker not in existing:
            f.seek(0, os.SEEK_END)
            f.write(
                "\n# Final report\n\n"
                f"## Quick summary\n\n{report['quick_summary']}\n\n"
                f"{marker}\n\n{report['detailed_narrative']}\n"
            )


def normalize_meters(meters):
    if not isinstance(meters, dict):
        return METER_DEFAULTS.copy()

    normalized = {}
    for meter_name, default in METER_DEFAULTS.items():
        value = meters.get(meter_name, default)
        try:
            value = int(value)
        except (TypeError, ValueError):
            value = default
        normalized[meter_name] = max(0, min(100, value))
    return normalized


def parse_model_json(response):
    start = response.find("{")
    end = response.rfind("}")
    if start < 0 or end < start:
        raise ValueError("Model response did not contain a JSON object")
    value = json.loads(response[start:end + 1])
    if not isinstance(value, dict):
        raise ValueError("Model JSON response must be an object")
    return value


def normalize_string_list(value, limit=12):
    if not isinstance(value, list):
        return []
    return [item.strip()[:300] for item in value if isinstance(item, str) and item.strip()][:limit]


def get_semester_label(year, semester_index):
    return f"Year {year} {'Fall' if semester_index == 0 else 'Spring'}"


def ensure_semester_chapters(box, box_name, state_db):
    chapters = box["semester_chapters"]
    for year in range(1, 5):
        for semester_index in range(2):
            label = get_semester_label(year, semester_index)
            if label in chapters:
                continue
            daily_history = [
                day for day in box["recent_days"]
                if day.startswith(f"[{label} -")
            ]
            core_memories = [
                memory for memory in box["core_memories"]
                if memory.startswith(f"[{label} -")
            ]
            meter_snapshot = box["semester_meter_snapshots"].get(label, {})
            chapter = ask_llm(
                "You are writing one chapter of a realistic college relationship novel. "
                "Use only the supplied events and memories; do not invent major events or resolve open questions without evidence. "
                "Write 3-5 connected paragraphs that show both characters' separate lives, choices, "
                "ordinary routines, conflict and repair, and how this semester changes what they expect from one another. "
                "Include specific supplied details, not a generic recap. Show any change between beginning and ending relationship meters "
                "as behavior rather than statistics. Make the ending lead naturally into the next semester.",
                f"Archetype: {box_name}\nSemester: {label}\n"
                f"Relationship status and meters at start and end: {meter_snapshot}\n"
                f"Semester events in chronological order:\n" + "\n".join(daily_history)
                + "\nMemories from this semester:\n" + ("\n".join(core_memories) or "No milestone memories recorded.")
                + f"\nMeters at semester end: {box['meters']}",
                temperature=0.55,
                num_ctx=8192,
            )
            if not isinstance(chapter, str) or not chapter.strip():
                raise ValueError(f"Semester chapter generation returned no text for {box_name} - {label}")
            chapters[label] = chapter
            save_checkpoint(state_db)


def create_final_report(box, box_name):
    chapters = "\n\n".join(
        f"### {label}\n{chapter}"
        for label, chapter in box["semester_chapters"].items()
    )
    raw = ask_llm(
        "You are the final narrator of a realistic four-year college relationship simulation. "
        "Return ONLY a JSON object with exactly these string keys: "
        '{"quick_summary":"2-4 sentences that state the relationship arc and ending",'
        '"detailed_narrative":"A substantial, novel-like retrospective of 8-12 paragraphs. '
        'Weave the semester chapters into one coherent story with a beginning, turning points, consequences, '
        'and an earned ending. Preserve the actual events, character agency, changing routines, friendships, '
        'school/work pressures, repair attempts, boundaries, and unresolved losses. Do not invent plot events. '
        'Make the three archetypes feel distinct and reflect the supplied final relationship state."}',
        f"Archetype: {box_name}\nFinal relationship status: {box['relationship_status']}\n"
        f"Final meters: {box['meters']}\nIndividual goals: {box['personal_goals']}\n"
        f"Unresolved threads at graduation: {box['open_threads']}\n"
        f"Supporting cast relationships: {box['cast_relationships']}\n"
        f"Core memories:\n" + "\n".join(box["core_memories"][-40:])
        + f"\nSemester chapters, chronological:\n{chapters}",
        temperature=0.55,
        num_ctx=16384,
        json_mode=True,
        timeout=600,
    )
    report = parse_model_json(raw)
    if (
        not isinstance(report.get("quick_summary"), str)
        or not report["quick_summary"].strip()
        or not isinstance(report.get("detailed_narrative"), str)
        or not report["detailed_narrative"].strip()
    ):
        raise ValueError(f"Final report for {box_name} is missing required text fields")
    return {
        "quick_summary": report["quick_summary"].strip(),
        "detailed_narrative": report["detailed_narrative"].strip(),
    }


def write_combined_summary(state_db, final_evaluations):
    summary_path = os.path.join(DATA_DIR, "simulation_summary.md")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("# Four-Year Simulation Report\n\n")
        f.write("## Quick summary\n\n")
        f.write("| Maya archetype | Relationship at graduation | Final meters | Overall arc |\n")
        f.write("| --- | --- | --- | --- |\n")
        for box_name, report in final_evaluations.items():
            box = state_db[box_name]
            meters_summary = ", ".join(
                f"{key.replace('_', ' ')} {value}"
                for key, value in box["meters"].items()
            )
            f.write(
                f"| {box_name} | {box['relationship_status']} | "
                f"{meters_summary} | "
                f"{report['quick_summary'].replace('|', '/')} |\n"
            )
        f.write("\n## Detailed stories\n\n")
        for box_name, report in final_evaluations.items():
            f.write(f"## {box_name}\n\n")
            f.write(f"{report['detailed_narrative']}\n\n")
    return summary_path


def run_simulation():
    os.makedirs(DATA_DIR, exist_ok=True)
    state_db = load_checkpoint()
    start_time = time.time()
    final_evaluations = {}

    for box_name, girl_prompt in ARCHETYPES.items():
        if box_name not in state_db or not isinstance(state_db[box_name], dict):
            state_db[box_name] = {
                "completed_days": 0,
                "meters": METER_DEFAULTS.copy(),
                "core_memories": [],
                "recent_days": [],
                "open_threads": [],
                "relationship_status": "newly acquainted",
                "personal_goals": {person: goals.copy() for person, goals in INITIAL_GOALS.items()},
                "cast_relationships": {},
                "semester_chapters": {},
                "semester_meter_snapshots": {},
                "final_report": {},
                "log_file": os.path.join(DATA_DIR, f"transcript_{box_name}.md"),
            }
            with open(state_db[box_name]["log_file"], "w", encoding="utf-8") as f:
                f.write(f"# 4-Year Daily College Simulation: {box_name}\n\n")
        else:
            box = state_db[box_name]
            box.setdefault("completed_days", 0)
            box.setdefault("meters", METER_DEFAULTS.copy())
            box.setdefault("core_memories", [])
            box.setdefault("recent_days", [])
            box.setdefault("open_threads", [])
            box.setdefault("relationship_status", "in progress")
            box.setdefault("personal_goals", {person: goals.copy() for person, goals in INITIAL_GOALS.items()})
            box.setdefault("cast_relationships", {})
            box.setdefault("semester_chapters", {})
            box.setdefault("semester_meter_snapshots", {})
            box.setdefault("final_report", {})
            box["log_file"] = os.path.join(DATA_DIR, f"transcript_{box_name}.md")

        box = state_db[box_name]
        box["meters"] = normalize_meters(box["meters"])
        if not isinstance(box["core_memories"], list):
            box["core_memories"] = []
        box["core_memories"] = [item for item in box["core_memories"] if isinstance(item, str)]
        if not isinstance(box["recent_days"], list):
            box["recent_days"] = []
        box["recent_days"] = [item for item in box["recent_days"] if isinstance(item, str)]
        if not isinstance(box["open_threads"], list):
            box["open_threads"] = []
        box["open_threads"] = normalize_string_list(box["open_threads"], limit=20)
        if not isinstance(box["personal_goals"], dict):
            box["personal_goals"] = {person: goals.copy() for person, goals in INITIAL_GOALS.items()}
        for person, goals in INITIAL_GOALS.items():
            box["personal_goals"][person] = normalize_string_list(
                box["personal_goals"].get(person, goals),
                limit=8,
            ) or goals.copy()
        if not isinstance(box["cast_relationships"], dict):
            box["cast_relationships"] = {}
        normalized_cast = {}
        for name, details in box["cast_relationships"].items():
            if not isinstance(name, str) or not isinstance(details, dict):
                continue
            try:
                encounters = max(0, int(details.get("encounters", 0)))
            except (TypeError, ValueError):
                encounters = 0
            relationship = details.get("relationship", "acquaintance")
            normalized_cast[name] = {
                "relationship": relationship[:300] if isinstance(relationship, str) else "acquaintance",
                "encounters": encounters,
            }
        box["cast_relationships"] = normalized_cast
        if not isinstance(box["semester_chapters"], dict):
            box["semester_chapters"] = {}
        box["semester_chapters"] = {
            label: chapter
            for label, chapter in box["semester_chapters"].items()
            if isinstance(label, str) and isinstance(chapter, str)
        }
        if not isinstance(box["semester_meter_snapshots"], dict):
            box["semester_meter_snapshots"] = {}
        box["semester_meter_snapshots"] = {
            label: snapshot
            for label, snapshot in box["semester_meter_snapshots"].items()
            if isinstance(label, str) and isinstance(snapshot, dict)
        }
        if not isinstance(box["final_report"], dict):
            box["final_report"] = {}
        if not isinstance(box.get("relationship_status"), str):
            box["relationship_status"] = "in progress"
        if not isinstance(box["completed_days"], int):
            box["completed_days"] = 0
        box["completed_days"] = max(0, min(4 * 2 * DAYS_PER_SEMESTER, box["completed_days"]))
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
            semester_label = get_semester_label(year, sem_idx)
            if day_in_sem == 1 and semester_label not in box["semester_meter_snapshots"]:
                box["semester_meter_snapshots"][semester_label] = {
                    "start": box["meters"].copy(),
                    "status_start": box["relationship_status"],
                }

            # Determine if today is an Anchor Event, NPC Encounter, Weekend, or Quiet Routine Day
            anchor = ANCHOR_EVENTS.get((year, sem_idx, day_in_sem))
            npc_event = None
            npc_name = None
            if not anchor and random.random() < 0.18:  # ~18% chance of an NPC curveball
                npc_name, npc_desc = random.choice(NPC_POOL)
                npc_event = f"NPC Encounter involving {npc_name} ({npc_desc})."
                previous = box["cast_relationships"].get(
                    npc_name,
                    {"relationship": "new acquaintance", "encounters": 0},
                )
                box["cast_relationships"][npc_name] = {
                    "relationship": previous["relationship"],
                    "encounters": previous["encounters"] + 1,
                }

            is_major_day = bool(anchor or npc_event or weekday in ["Friday", "Saturday"])
            num_turns = 3 if is_major_day else 1
            memory_block = format_memory_block(box)
            scene_setup = ask_llm(
                "You are a grounded college-life narrator. Create one plausible scene of 1-2 sentences. "
                "Respect the characters' goals, schedules, finances, friendships, boundaries, and unresolved history. "
                "Ordinary days should feel ordinary; do not make every interaction dramatic. "
                "Treat NPCs as people with their own motives, not as jealousy devices.",
                f"Date: {date_label}\nAnchor Event: {anchor or 'None'}\nNPC Event: {npc_event or 'None'}\n\n{memory_block}",
                temperature=0.65,
            )

            day_lines = [f"### {date_label}", f"*Narrator: {scene_setup}*"]
            print(f"[{box_name}] {date_label} | Exchanges: {num_turns}")

            for turn in range(1, num_turns + 1):
                recent_chat = "\n".join(day_lines[-6:])
                exchange_raw = ask_llm(
                    f"{GUY_A_PROMPT}\n\n{girl_prompt}\n\n"
                    "Write one believable exchange between Alex and Maya. Keep each voice distinct, "
                    "let them react to what was just said, and avoid resolving a long-running issue in one turn. "
                    "Return JSON with exactly four string keys: alex_thought, alex_speech, maya_thought, maya_speech. "
                    "Thoughts are private, brief, and should not simply repeat the spoken lines. "
                    "Each spoken line should sound natural and specific to the scene.",
                    f"Date: {date_label}; exchange {turn}/{num_turns}\n"
                    f"Today's scene: {scene_setup}\nRecent dialogue:\n{recent_chat}\n\n{memory_block}",
                    temperature=0.75,
                    json_mode=True,
                )
                exchange = parse_model_json(exchange_raw)
                for key in ("alex_thought", "alex_speech", "maya_thought", "maya_speech"):
                    if not isinstance(exchange.get(key), str) or not exchange[key].strip():
                        raise ValueError(f"Conversation response is missing {key} on {date_label}")
                day_lines.extend([
                    f"- Alex (Thought): {exchange['alex_thought'].strip()}",
                    f"- Alex: {exchange['alex_speech'].strip()}",
                    f"- Maya (Thought): {exchange['maya_thought'].strip()}",
                    f"- Maya: {exchange['maya_speech'].strip()}",
                ])

            day_transcript = "\n".join(day_lines)
            update_raw = ask_llm(
                "You are a careful relationship-state tracker. Use the events and dialogue, not stereotypes, "
                "to update the couple's emotional meters. Autonomy means room for independent friendships and goals; "
                "conflict_repair means ability to acknowledge harm and reconnect; communication means clarity and listening. "
                "Never treat jealousy or control as proof of love. Use small integer deltas (-3 to +3). "
                "Track meaningful threads as opened, progressed, resolved, or unresolved. "
                "Return JSON with keys daily_summary, is_core_memory, core_memory_note, relationship_status, "
                "open_threads, personal_goals, cast_updates, and affection_delta, trust_delta, jealousy_delta, resentment_delta, "
                "stress_delta, communication_delta, conflict_repair_delta, autonomy_delta. "
                "daily_summary is one concrete sentence. open_threads is an array of up to 8 concise unresolved issues. "
                "personal_goals is an object with Alex and Maya arrays; preserve goals unless the day meaningfully changes them. "
                "cast_updates is an object keyed only by NPCs present today, with a concise changed or reaffirmed relationship. "
                "Treat significant anchor events and earned moments of repair or rupture as core-memory candidates. "
                "Status is a short plain-language phrase, not a diagnosis.",
                f"Current relationship status: {box['relationship_status']}\n"
                f"Current meters: {box['meters']}\nOpen threads: {box['open_threads']}\n"
                f"Personal goals: {box['personal_goals']}\nSupporting cast: {box['cast_relationships']}\n"
                f"NPC present today: {npc_name or 'None'}\n\nToday's Events:\n{day_transcript}",
                temperature=0.2,
                json_mode=True,
            )
            parsed = parse_model_json(update_raw)

            for meter_name in METER_DEFAULTS:
                try:
                    delta = int(parsed.get(f"{meter_name}_delta", 0))
                except (TypeError, ValueError):
                    delta = 0
                delta = max(-3, min(3, delta))
                box["meters"][meter_name] = max(
                    0,
                    min(100, box["meters"][meter_name] + delta),
                )
            daily_summary = parsed.get("daily_summary")
            if not isinstance(daily_summary, str) or not daily_summary.strip():
                daily_summary = "The day passed without a clearly recorded turning point."
            box["recent_days"].append(f"[{date_label}] {daily_summary.strip()}")
            core_memory_note = parsed.get("core_memory_note")
            if parsed.get("is_core_memory") and isinstance(core_memory_note, str) and core_memory_note.strip():
                box["core_memories"].append(f"[{date_label}] {core_memory_note.strip()}")
            if isinstance(parsed.get("relationship_status"), str) and parsed["relationship_status"].strip():
                box["relationship_status"] = parsed["relationship_status"].strip()[:100]
            cast_updates = parsed.get("cast_updates")
            if npc_name and isinstance(cast_updates, dict):
                update = cast_updates.get(npc_name)
                if isinstance(update, str) and update.strip():
                    box["cast_relationships"][npc_name]["relationship"] = update.strip()[:300]
            if isinstance(parsed.get("open_threads"), list):
                box["open_threads"] = normalize_string_list(parsed["open_threads"], limit=8)
            goals = parsed.get("personal_goals")
            if isinstance(goals, dict):
                for person in ("Alex", "Maya"):
                    updated_goals = normalize_string_list(goals.get(person), limit=8)
                    if updated_goals:
                        box["personal_goals"][person] = updated_goals
            if day_in_sem == DAYS_PER_SEMESTER or global_day == total_days:
                snapshot = box["semester_meter_snapshots"].setdefault(semester_label, {})
                snapshot["end"] = box["meters"].copy()
                snapshot["status_end"] = box["relationship_status"]

            # Append today's full scene directly to the Markdown transcript file
            with open(box["log_file"], "a", encoding="utf-8") as f:
                f.write(day_transcript + "\n")
                f.write(f"> End of Day Meters: {box['meters']}\n\n---\n\n")

            box["completed_days"] = global_day
            save_checkpoint(state_db)

        if box["completed_days"] >= total_days:
            ensure_semester_chapters(box, box_name, state_db)
            report = box["final_report"]
            if not isinstance(report.get("quick_summary"), str) or not isinstance(report.get("detailed_narrative"), str):
                print(f"\nWriting the final narrative for {box_name}...")
                report = create_final_report(box, box_name)
                box["final_report"] = report
                append_final_evaluation(box, report)
                save_checkpoint(state_db)
            else:
                append_final_evaluation(box, report)
            final_evaluations[box_name] = report

    elapsed_hrs = round((time.time() - start_time) / 3600, 2)
    if len(final_evaluations) == len(ARCHETYPES):
        summary_path = write_combined_summary(state_db, final_evaluations)
        total_simulation_days = len(ARCHETYPES) * total_days
        print(f"\nAll {total_simulation_days:,} simulation days complete! Summary written to {summary_path}")
    else:
        print(f"\nSimulation incomplete. Checkpoint: {CHECKPOINT_FILE}")
    print(f"Total session runtime: {elapsed_hrs} hours.")


if __name__ == "__main__":
    run_simulation()