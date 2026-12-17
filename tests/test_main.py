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

    def fake_llm(self, system, user, temperature=0.8, num_ctx=4096, json_mode=False, timeout=300):
        if "four string keys" in system:
            return json.dumps({
                "alex_thought": "He wonders if he has been listening.",
                "alex_speech": "I want to hear what you think.",
                "maya_thought": "She appreciates the question.",
                "maya_speech": "Thanks for asking me directly.",
            })
        if "daily_summary" in system:
            return json.dumps({
                "daily_summary": "A mock day.",
                "is_core_memory": False,
                "core_memory_note": "",
                "relationship_status": "getting to know each other",
                "open_threads": [],
                "personal_goals": {
                    "Alex": ["Study computer science"],
                    "Maya": ["Join a creative group"],
                },
                "affection_delta": 1,
                "trust_delta": 1,
                "jealousy_delta": 0,
                "resentment_delta": 0,
                "stress_delta": 0,
                "communication_delta": 1,
                "conflict_repair_delta": 0,
                "autonomy_delta": 1,
            })
        if "quick_summary" in system:
            return json.dumps({
                "quick_summary": "They grow closer while learning to respect separate goals.",
                "detailed_narrative": "A detailed mock narrative across the college years.",
            })
        if "one chapter" in system:
            return "A grounded chapter about this semester."
        return "Mock scene."

    def test_load_checkpoint_replaces_valid_malformed_json_type(self):
        with open(main.CHECKPOINT_FILE, "w", encoding="utf-8") as f:
            json.dump([], f)

        self.assertEqual(main.load_checkpoint(), {})

    def test_checkpoint_and_summary_are_created(self):
        with patch.object(main, "ask_llm", side_effect=self.fake_llm) as mocked_llm:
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
            self.assertEqual(
                state[name]["final_report"]["quick_summary"],
                "They grow closer while learning to respect separate goals.",
            )
            self.assertEqual(len(state[name]["semester_chapters"]), 8)
            self.assertTrue(os.path.isfile(os.path.join(
                self.temp_dir.name,
                f"transcript_{name}.md",
            )))
        with open(summary, "r", encoding="utf-8") as f:
            report = f.read()
        self.assertLess(report.index("## Quick summary"), report.index("## Detailed stories"))
        self.assertIn("A detailed mock narrative", report)
        exchange_calls = [
            call for call in mocked_llm.call_args_list
            if "four string keys" in call.args[0]
        ]
        self.assertGreater(len(exchange_calls), 0)
        self.assertTrue(all(call.kwargs.get("json_mode") for call in exchange_calls))

    def test_completed_run_is_idempotent(self):
        with patch.object(main, "ask_llm", side_effect=self.fake_llm):
            main.run_simulation()
            transcript = os.path.join(self.temp_dir.name, "transcript_Normal_Romance.md")
            with open(transcript, "r", encoding="utf-8") as f:
                first_run = f.read()
            main.run_simulation()
            with open(transcript, "r", encoding="utf-8") as f:
                second_run = f.read()

        self.assertEqual(
            second_run.count("## Detailed four-year narrative"),
            first_run.count("## Detailed four-year narrative"),
        )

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
            "communication": 35,
            "conflict_repair": 25,
            "autonomy": 35,
        })


class VertexClientTests(unittest.TestCase):
    def setUp(self):
        self.original_credentials = main._credentials
        self.original_project = main.GCP_PROJECT
        self.original_region = main.GCP_REGION
        self.original_model = main.MODEL
        main._credentials = None
        main.GCP_PROJECT = "test-project"
        main.GCP_REGION = "us-west2"
        main.MODEL = "deepseek/deepseek-v3.1-maas"

    def tearDown(self):
        main._credentials = self.original_credentials
        main.GCP_PROJECT = self.original_project
        main.GCP_REGION = self.original_region
        main.MODEL = self.original_model

    def make_response(self, content):
        response = unittest.mock.Mock()
        response.json.return_value = {
            "choices": [{"message": {"content": content}}],
        }
        return response

    @patch("main.requests.post")
    @patch("main.GoogleAuthRequest")
    @patch("main.google.auth.default")
    def test_request_uses_vertex_openai_payload_and_refreshes_adc(
        self,
        default_credentials,
        auth_request,
        post,
    ):
        credentials = unittest.mock.Mock(valid=False, token="refreshed-token")
        default_credentials.return_value = (credentials, None)
        post.return_value = self.make_response('{"ok": true}')

        result = main.ask_llm("system", "user", temperature=0.4, json_mode=True)

        self.assertEqual(result, '{"ok": true}')
        default_credentials.assert_called_once_with(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
        credentials.refresh.assert_called_once_with(auth_request.return_value)
        args, kwargs = post.call_args
        self.assertEqual(
            args[0],
            "https://us-west2-aiplatform.googleapis.com/v1/projects/test-project/"
            "locations/us-west2/endpoints/openapi/chat/completions",
        )
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer refreshed-token")
        self.assertEqual(kwargs["json"]["model"], "deepseek/deepseek-v3.1-maas")
        self.assertEqual(kwargs["json"]["temperature"], 0.4)
        self.assertEqual(kwargs["json"]["max_tokens"], 4096)
        self.assertEqual(
            kwargs["json"]["response_format"],
            {"type": "json_object"},
        )
        self.assertEqual(len(kwargs["json"]["messages"]), 2)

    @patch("main.requests.post")
    @patch("main.GoogleAuthRequest")
    @patch("main.google.auth.default")
    def test_global_vertex_endpoint_and_malformed_json_retry(
        self,
        default_credentials,
        _auth_request,
        post,
    ):
        main.GCP_REGION = "global"
        credentials = unittest.mock.Mock(valid=True, token="token")
        default_credentials.return_value = (credentials, None)
        post.side_effect = [
            self.make_response("not json"),
            self.make_response('{"recovered": true}'),
        ]

        with patch("main.time.sleep"):
            result = main.ask_llm("system", "user", json_mode=True)

        self.assertEqual(result, '{"recovered": true}')
        self.assertEqual(post.call_count, 2)
        self.assertEqual(
            post.call_args.args[0],
            "https://aiplatform.googleapis.com/v1/projects/test-project/"
            "locations/global/endpoints/openapi/chat/completions",
        )
        credentials.refresh.assert_not_called()


if __name__ == "__main__":
    unittest.main()
