import json
import os
import tempfile
import unittest
from unittest.mock import patch

import main


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.original_data_dir = main.DATA_DIR
        self.original_checkpoint_file = main.CHECKPOINT_FILE
        self.original_days = main.DAYS_PER_SEMESTER
        main.DATA_DIR = self.temp_dir.name
        main.CHECKPOINT_FILE = os.path.join(self.temp_dir.name, "sim_checkpoint.json")
        main.DAYS_PER_SEMESTER = 1

    def tearDown(self):
        main.DATA_DIR = self.original_data_dir
        main.CHECKPOINT_FILE = self.original_checkpoint_file
        main.DAYS_PER_SEMESTER = self.original_days
        self.temp_dir.cleanup()

    def fake_llm(self, system, user, temperature=0.8, num_ctx=4096):
        if "valid JSON" in system:
            return json.dumps({
                "daily_summary": "A mock day.",
                "is_core_memory": False,
                "core_memory_note": "",
                "affection_delta": 1,
                "trust_delta": 1,
                "jealousy_delta": 0,
                "resentment_delta": 0,
                "stress_delta": 0,
            })
        if "narrative analysis" in system:
            return "Mock final analysis."
        return "Mock scene."

    def test_load_checkpoint_replaces_valid_malformed_json_type(self):
        with open(main.CHECKPOINT_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)

        self.assertEqual(main.load_checkpoint(), {})

    def test_checkpoint_and_summary_are_created(self):
        with patch.object(main, "ask_llm", side_effect=self.fake_llm):
            main.run_simulation()

        checkpoint = os.path.join(self.temp_dir.name, "sim_checkpoint.json")
        summary = os.path.join(self.temp_dir.name, "simulation_summary.md")
        self.assertTrue(os.path.isfile(checkpoint))
        self.assertTrue(os.path.isfile(summary))

        with open(checkpoint, "r", encoding="utf-8") as f:
            state = json.load(f)
        self.assertEqual(set(state), set(main.ARCHETYPES))
        for name in main.ARCHETYPES:
            self.assertEqual(state[name]["completed_days"], 8)
            self.assertEqual(state[name]["final_evaluation"], "Mock final analysis.")
            self.assertTrue(os.path.isfile(os.path.join(
                self.temp_dir.name,
                f"transcript_{name}.md",
            )))

    def test_malformed_meter_values_are_normalized(self):
        meters = {
            "affection": "bad",
            "trust": None,
            "jealousy": 500,
            "resentment": -20,
            "stress": "50",
        }

        self.assertEqual(main.normalize_meters(meters), {
            "affection": 20,
            "trust": 30,
            "jealousy": 100,
            "resentment": 0,
            "stress": 50,
        })


if __name__ == "__main__":
    unittest.main()
