"""Progressive chain invariants without running a diffusion model."""

import asyncio
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from PIL import Image

from app.config.settings import settings
from app.services.candidate_spec import build_candidate_spec
from app.services.comfyui_client import (ComfyUIClient, ComfyUIError, SubmissionRejected,
                                         SubmissionUncertain, build_workflow, write_json)
from app.services.image_execution import _attempt_progressive_output
from app.services.image_execution import execute_image_job
from app.schemas.image_job_state import ImageJobState, ImageOutputRecord
from app.services.job_persistence import load_image_job_state, persist_image_job_state
from app.services.layer_plan import build_layer_plan, validation_design
from app.services.prompt_compiler import (_sdxl_spatial_contract, _spatial_instruction,
                                          compile_candidate_prompt, compile_layer_prompt)
from tests.test_candidate_spec_compiler import CASES, document_for
from tests.test_candidate_retry_integration import document


class FakeClient:
    def __init__(self, directory, fail_layer=None, fail_times=0, stop_layer=None):
        self.directory = directory
        self.fail_layer = fail_layer
        self.fail_times = fail_times
        self.stop_layer = stop_layer
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return None

    async def generate_image(self, reference, engine, direction, _positive, _negative, **kwargs):
        layer = kwargs["layer"]
        source = kwargs["source_image_path"]
        scratch = kwargs["working_directory"]
        source_sha = hashlib.sha256(source.read_bytes()).hexdigest() if source else None
        self.calls.append({"layer": layer.layer_id, "source": source,
                           "source_sha": source_sha, "expected_sha": kwargs["source_image_sha256"],
                           "seed": kwargs["seed_override"], "denoise": layer.denoise,
                           "compiled_prompt": kwargs["compiled_prompt"].record(),
                           "sampling_profile": (kwargs["sampling_profile"].record()
                                                if kwargs["sampling_profile"] is not None else None),
                           "replay_sha": kwargs.get("replay_expected_sha256"),
                           "execution": kwargs["generation_execution_number"],
                           "scratch": scratch, "source_exists": source.is_file() if source else None,
                           "older_released": not (scratch / f"image-{direction.lower()}.layer-{layer.layer_id - 2}.png").exists()
                           if layer.layer_id >= 3 else None,
                           "final_exists": (self.directory / f"image-{direction.lower()}.png").exists()})
        if layer.layer_id == self.stop_layer:
            raise ComfyUIError("Transport not ready")
        suffix = f".layer-{layer.layer_id}" if layer.layer_id < 4 else ""
        stem = f"image-{direction.lower()}{suffix}"
        record_path = self.directory / f"{stem}.json"
        prior = json.loads(record_path.read_text()) if record_path.is_file() else {}
        attempt = prior.get("attempt_count", 0) + 1
        if layer.layer_id == self.fail_layer and self.fail_times:
            self.fail_times -= 1
            write_json(record_path, {"status": "rejected", "attempt_count": attempt,
                                     "seed": kwargs["seed_override"], "layer_id": layer.layer_id,
                                     "generation_execution_number": kwargs["generation_execution_number"],
                                     "prompt_id": f"prompt-{len(self.calls)}",
                                     "generated_output_sha256": hashlib.sha256(b"rejected").hexdigest(),
                                     "rejection_reason": "MOTIF_DRIFT: missing motif"})
            raise ComfyUIError("MOTIF_DRIFT: missing motif")
        image_path = scratch / f"{stem}.png"
        Image.new("RGB", (16, 24), (layer.layer_id * 40, 80, 100)).save(image_path)
        sha = hashlib.sha256(image_path.read_bytes()).hexdigest()
        record = {"status": "complete", "reference_number": reference,
                  "engine_id": engine, "direction_id": direction, "layer_id": layer.layer_id,
                  "candidate_spec_sha256": kwargs["spec_sha256"], "sha256": sha,
                  "generation_execution_number": kwargs["generation_execution_number"],
                  "seed": kwargs["seed_override"], "attempt_count": attempt,
                  "output_path": None, "prompt_id": f"prompt-{len(self.calls)}",
                  "workflow_sha256": hashlib.sha256(b"workflow").hexdigest(), "reused": False,
                  "compiled_prompt": kwargs["compiled_prompt"].record(),
                  "sampling_profile": (kwargs["sampling_profile"].record()
                                       if kwargs["sampling_profile"] is not None else None),
                  "final_validation": {"decision": "accepted", "sha256": sha}}
        write_json(record_path, record)
        return {**record, "working_image_path": str(image_path)}

    async def recover_submission(self, _request_id):
        return "recovered-prompt"

    async def _wait_for_generation(self, _prompt_id, _record, _record_path):
        return {"status": {"completed": True}}


class ProgressiveGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.engine = settings.engine_2_id
        self.direction = "B"
        self.directory = self.root / "ABCDEF-123456" / "backgrounds" / self.engine
        self.directory.mkdir(parents=True)
        self.output = SimpleNamespace(engine_id=self.engine, direction_id=self.direction,
                                      seed=None, prompt_id=None, workflow_sha256=None)

    def run_chain(self, client):
        with patch.object(settings, "programme_data_path", self.root), \
             patch("app.services.image_execution.ComfyUIClient", return_value=client), \
             patch("app.services.image_execution._workflow_dimensions", return_value=(16, 24)), \
             patch("app.services.image_execution.update_output"):
            return asyncio.run(_attempt_progressive_output(
                state=SimpleNamespace(), document=document(), output=self.output,
                reference_number="ABCDEF-123456"))

    def chain_state(self):
        return json.loads((self.directory / "image-b.progressive.json").read_text())

    def run_job(self, client):
        from app.services import image_execution as execution

        class Lease:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                pass

        class Response:
            def json(self):
                return {"models": [], "queue_running": [], "queue_pending": []}

            def raise_for_status(self):
                pass

        class Http:
            def __init__(self, **_kwargs):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *_args):
                pass

            async def get(self, _url):
                return Response()

        async def prepare(_client, _reference, output, _current):
            return output.engine_id

        client.request = AsyncMock(return_value=Response())
        client.release_models = AsyncMock()
        with patch.object(settings, "programme_data_path", self.root), \
             patch.object(execution, "GPULease", Lease), \
             patch.object(execution.httpx, "AsyncClient", Http), \
             patch.object(execution, "ComfyUIClient", return_value=client), \
             patch.object(execution, "load_prompts_document", return_value=document()), \
             patch.object(execution, "build_execution_plan", return_value={
                 "execution_order": [{"engine_id": self.engine, "direction": self.direction}]}), \
             patch.object(execution, "_prepare_engine", side_effect=prepare), \
             patch.object(execution, "_workflow_dimensions", return_value=(16, 24)):
            return asyncio.run(execute_image_job("ABCDEF-123456"))

    def persist_job(self):
        state = ImageJobState(reference_number="ABCDEF-123456", status="ready",
                              current_stage="planned", total_outputs=1, completed_outputs=0,
                              outputs=[ImageOutputRecord(engine_id=self.engine, engine_label="SDXL",
                                                         direction_id=self.direction, status="pending")])
        with patch.object(settings, "programme_data_path", self.root):
            persist_image_job_state(state)

    def test_execute_image_job_rebuilds_after_progressive_transport_interruption(self):
        self.persist_job()
        first = FakeClient(self.directory, stop_layer=3)
        interrupted = self.run_job(first)
        self.assertEqual(interrupted.outputs[0].status, "pending")
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)
        resumed = FakeClient(self.directory)
        complete = self.run_job(resumed)
        self.assertEqual(complete.outputs[0].status, "complete")
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual([call["execution"] for call in resumed.calls], [3, 4, 5, 6])
        self.assertFalse(list(self.directory.glob("image-b.layer-*.png")))

    def test_completed_job_visit_retries_cleanup_without_generation(self):
        self.assertEqual(self.run_chain(FakeClient(self.directory)), (True, 1))
        write_json(self.directory / "image-b.layer-1.json", {"temporary": True})
        state = ImageJobState(reference_number="ABCDEF-123456", status="ready",
                              current_stage="planned", total_outputs=1, completed_outputs=1,
                              outputs=[ImageOutputRecord(engine_id=self.engine, engine_label="SDXL",
                                                         direction_id=self.direction, status="complete")])
        with patch.object(settings, "programme_data_path", self.root):
            persist_image_job_state(state)
        client = FakeClient(self.directory)
        self.run_job(client)
        with patch.object(settings, "programme_data_path", self.root):
            result = load_image_job_state("ABCDEF-123456")
        self.assertEqual(result.outputs[0].status, "complete")
        self.assertFalse((self.directory / "image-b.layer-1.json").exists())
        self.assertEqual(client.calls, [])

    def test_interrupted_canvas_replays_accepted_historical_seeds(self):
        self.persist_job()
        first = FakeClient(self.directory, stop_layer=3)
        self.assertEqual(self.run_job(first).outputs[0].status, "pending")
        original_seeds = [call["seed"] for call in first.calls[:2]]
        self.assertEqual(self.chain_state()["last_accepted_layer_id"], 2)
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_job(resumed).outputs[0].status, "complete")
        self.assertEqual([call["seed"] for call in resumed.calls[:2]], original_seeds)
        self.assertEqual([call["compiled_prompt"] for call in resumed.calls[:2]],
                         [call["compiled_prompt"] for call in first.calls[:2]])
        self.assertEqual([call["sampling_profile"] for call in resumed.calls[:2]],
                         [call["sampling_profile"] for call in first.calls[:2]])
        self.assertEqual([call["replay_sha"] for call in resumed.calls[:2]],
                         [entry["sha256"] for entry in self.chain_state()["accepted_layers"].values()][:2])
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual(resumed.calls[1]["expected_sha"], resumed.calls[1]["source_sha"])

    def test_replay_pixel_drift_fails_closed(self):
        class ChangedPixels(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                result = await super().generate_image(reference, engine, direction,
                                                      positive, negative, **kwargs)
                if kwargs.get("replay_expected_sha256") and kwargs["layer"].layer_id == 1:
                    path = Path(result["working_image_path"])
                    Image.new("RGB", (16, 24), (220, 10, 10)).save(path)
                    result["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                return result

        with self.assertRaises(ComfyUIError):
            self.run_chain(FakeClient(self.directory, stop_layer=3))
        with self.assertRaisesRegex(ComfyUIError, "Replayed accepted layer changed pixels"):
            self.run_chain(ChangedPixels(self.directory))
        self.assertFalse((self.directory / "image-b.png").exists())

    def test_replay_failure_never_tries_a_new_foundation_seed(self):
        with self.assertRaises(ComfyUIError):
            self.run_chain(FakeClient(self.directory, stop_layer=3))
        original_seed = self.chain_state()["accepted_layers"]["1"]["seed"]
        failing = FakeClient(self.directory, fail_layer=1, fail_times=1)
        with self.assertRaises(ComfyUIError):
            self.run_chain(failing)
        self.assertEqual([call["layer"] for call in failing.calls], [1])
        self.assertEqual(failing.calls[0]["seed"], original_seed)

    def test_corrupt_accepted_replay_history_fails_before_submission(self):
        with self.assertRaises(ComfyUIError):
            self.run_chain(FakeClient(self.directory, stop_layer=3))
        path = self.directory / "image-b.progressive.json"
        chain = self.chain_state()
        chain["accepted_layers"]["2"]["sha256"] = "0" * 64
        write_json(path, chain)
        resumed = FakeClient(self.directory)
        with self.assertRaisesRegex(ComfyUIError, "SHA-256 history changed"):
            self.run_chain(resumed)
        self.assertEqual(resumed.calls, [])

    def test_execute_image_job_does_not_resume_corrupt_progressive_state(self):
        self.persist_job()
        self.assertEqual(self.run_job(FakeClient(self.directory, stop_layer=3)).outputs[0].status,
                         "pending")
        chain = self.chain_state()
        chain["candidate_spec_sha256"] = "corrupt"
        write_json(self.directory / "image-b.progressive.json", chain)
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_job(resumed).outputs[0].status, "failed")
        self.assertEqual(resumed.calls, [])

    def test_initial_layer_upload_failure_does_not_consume_execution(self):
        client = FakeClient(self.directory, stop_layer=2)
        with self.assertRaises(ComfyUIError):
            self.run_chain(client)
        chain = self.chain_state()
        self.assertEqual(chain["generation_execution_count"], 1)
        self.assertEqual(chain["last_accepted_layer_id"], 1)
        self.assertEqual(chain["chain_seed"], client.calls[0]["seed"])
        self.assertFalse((self.directory / "image-b.layer-2.json").exists())
        self.assertFalse(client.calls[0]["scratch"].exists())
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual([call["execution"] for call in resumed.calls], [2, 3, 4, 5])

    def test_retry_upload_failure_before_submission_does_not_consume_execution(self):
        class UploadFailsAfterRejection(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2 and self.fail_times == 0:
                    raise ComfyUIError("upload unavailable")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        client = UploadFailsAfterRejection(self.directory, fail_layer=2, fail_times=1)
        with self.assertRaises(ComfyUIError):
            self.run_chain(client)
        record_path = self.directory / "image-b.layer-2.json"
        prior = record_path.read_bytes()
        chain = self.chain_state()
        self.assertEqual(chain["generation_execution_count"], 2)
        self.assertEqual([entry["number"] for entry in chain["executions"]], [1, 2])
        self.assertEqual(json.loads(prior)["generation_execution_number"], 2)
        self.assertEqual(json.loads(prior)["attempt_count"], 1)
        self.assertEqual(record_path.read_bytes(), prior)
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual(resumed.calls[0]["seed"], chain["chain_seed"])
        self.assertEqual([call["execution"] for call in resumed.calls], [3, 4, 5, 6])
        self.assertEqual(self.chain_state()["accepted_layers"]["2"]["attempt_count"], 2)

    def test_restart_discards_unsubmitted_reservation_then_rebuilds(self):
        class InterruptAfterRejection(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2 and self.fail_times == 0:
                    raise KeyboardInterrupt("process stopped before retry submission")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        with self.assertRaises(KeyboardInterrupt):
            self.run_chain(InterruptAfterRejection(self.directory, fail_layer=2, fail_times=1))
        self.assertEqual(self.chain_state()["generation_execution_count"], 3)
        self.assertEqual(self.chain_state()["executions"][-1]["status"], "reserved")
        self.assertEqual(json.loads((self.directory / "image-b.layer-2.json").read_text())[
            "generation_execution_number"], 2)
        self.assertEqual(self.run_chain(FakeClient(self.directory)), (True, 1))
        self.assertEqual(self.chain_state()["generation_execution_count"], 6)

    def test_uncertain_submission_preserves_reserved_execution(self):
        class UncertainClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "prepared", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"],
                        "request_id": "uncertain-request"})
                    raise SubmissionUncertain("prompt outcome unknown")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        with self.assertRaises(ComfyUIError):
            self.run_chain(UncertainClient(self.directory))
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)
        self.assertEqual(self.chain_state()["executions"][-1]["status"], "prepared")
        self.assertEqual(self.run_chain(FakeClient(self.directory)), (True, 1))
        self.assertEqual(self.chain_state()["generation_execution_count"], 6)

    def test_unresolved_submission_blocks_new_canvas(self):
        class UncertainClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "prepared", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"],
                        "request_id": "uncertain-request"})
                    raise SubmissionUncertain("prompt outcome unknown")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        class StillUnresolved(FakeClient):
            async def recover_submission(self, _request_id):
                return None

        with self.assertRaises(ComfyUIError):
            self.run_chain(UncertainClient(self.directory))
        resumed = StillUnresolved(self.directory)
        with self.assertRaises(ComfyUIError):
            self.run_chain(resumed)
        self.assertEqual(resumed.calls, [])
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)

    def test_submitted_progressive_execution_is_not_double_counted_after_restart(self):
        class SubmittedClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "submitted", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"], "prompt_id": "accepted-id"})
                    raise ComfyUIError("history polling unavailable")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        with self.assertRaises(ComfyUIError):
            self.run_chain(SubmittedClient(self.directory))
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)
        self.assertEqual(self.run_chain(FakeClient(self.directory)), (True, 1))
        self.assertEqual(self.chain_state()["generation_execution_count"], 6)

    def test_timed_out_submitted_execution_is_reconciled_before_rebuild(self):
        class TimedOutClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "runtime_failed", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"],
                        "prompt_id": "accepted-id", "error": "ComfyUI generation timed out."})
                    raise ComfyUIError("ComfyUI generation timed out.")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        class StillRunning(FakeClient):
            async def _wait_for_generation(self, _prompt_id, _record, _record_path):
                raise ComfyUIError("history still unavailable")

        with self.assertRaises(ComfyUIError):
            self.run_chain(TimedOutClient(self.directory))
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)
        resumed = StillRunning(self.directory)
        with self.assertRaises(ComfyUIError):
            self.run_chain(resumed)
        self.assertEqual(resumed.calls, [])
        self.assertEqual(self.chain_state()["generation_execution_count"], 2)
        complete = FakeClient(self.directory)
        self.assertEqual(self.run_chain(complete), (True, 1))
        self.assertEqual([call["execution"] for call in complete.calls], [3, 4, 5, 6])

    def test_definite_prompt_rejection_rolls_back_current_reservation(self):
        class RejectedClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "runtime_failed", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"],
                        "error": "node_errors", "prompt_id": None})
                    raise SubmissionRejected("node_errors")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        with self.assertRaises(ComfyUIError):
            self.run_chain(RejectedClient(self.directory))
        self.assertEqual(self.chain_state()["generation_execution_count"], 1)
        self.assertFalse((self.directory / "image-b.layer-2.json").exists())

    def test_remote_runtime_failure_after_prompt_id_counts(self):
        class RuntimeFailedClient(FakeClient):
            async def generate_image(self, reference, engine, direction, positive, negative, **kwargs):
                if kwargs["layer"].layer_id == 2:
                    write_json(self.directory / "image-b.layer-2.json", {
                        "status": "runtime_failed", "generation_execution_number": kwargs["generation_execution_number"],
                        "attempt_count": 1, "seed": kwargs["seed_override"],
                        "error": "execution_error", "prompt_id": "accepted-id",
                        "remote_status": {"status_str": "error"}})
                    raise ComfyUIError("execution_error")
                return await super().generate_image(reference, engine, direction,
                                                    positive, negative, **kwargs)

        client = RuntimeFailedClient(self.directory)
        self.assertEqual(self.run_chain(client), (False, 0))
        self.assertEqual(self.chain_state()["generation_execution_count"], 9)
        self.assertEqual(len([entry for entry in self.chain_state()["executions"]
                              if entry["layer_id"] == 2]), 8)

    def test_four_layers_use_accepted_pixels_and_one_continuity_seed(self):
        client = FakeClient(self.directory)
        self.assertEqual(self.run_chain(client), (True, 1))
        self.assertEqual([call["layer"] for call in client.calls], [1, 2, 3, 4])
        self.assertEqual([call["denoise"] for call in client.calls], [None, .55, .40, .25])
        self.assertEqual(len({call["seed"] for call in client.calls}), 1)
        for index in range(1, 4):
            self.assertEqual(client.calls[index]["source_sha"], client.calls[index]["expected_sha"])
            self.assertTrue(client.calls[index]["source_exists"])
            self.assertNotEqual(client.calls[index]["source"].parent, self.directory)
        self.assertTrue((self.directory / "image-b.png").is_file())
        self.assertFalse(list(self.directory.glob("image-b.layer-*.png")))
        self.assertFalse(client.calls[0]["scratch"].exists())
        self.assertTrue(client.calls[2]["older_released"])
        chain = json.loads((self.directory / "image-b.progressive.json").read_text())
        self.assertEqual(chain["generation_execution_count"], 4)
        self.assertEqual(chain["last_accepted_layer_id"], 4)

    def test_rejected_layer_retries_from_prior_accepted_layer_with_fresh_seed(self):
        client = FakeClient(self.directory, fail_layer=3, fail_times=1)
        self.assertEqual(self.run_chain(client), (True, 1))
        self.assertEqual([call["layer"] for call in client.calls], [1, 2, 3, 3, 4])
        self.assertEqual(client.calls[2]["source"], client.calls[3]["source"])
        self.assertEqual(client.calls[2]["source_sha"], client.calls[3]["source_sha"])
        self.assertNotEqual(client.calls[2]["seed"], client.calls[3]["seed"])
        self.assertEqual(client.calls[3]["seed"], client.calls[4]["seed"])

    def test_retry_seed_replaces_chain_seed_and_rejected_pixels_never_propagate(self):
        client = FakeClient(self.directory, fail_layer=2, fail_times=1)
        with patch("app.services.image_execution.secrets.randbits", side_effect=[100, 987]):
            self.assertEqual(self.run_chain(client), (True, 1))
        self.assertEqual([call["seed"] for call in client.calls], [100, 100, 987, 987, 987])
        self.assertEqual([call["layer"] for call in client.calls], [1, 2, 2, 3, 4])
        self.assertEqual(client.calls[3]["source_sha"], client.calls[3]["expected_sha"])
        self.assertNotEqual(client.calls[3]["source_sha"], hashlib.sha256(b"rejected").hexdigest())
        self.assertFalse(list(self.directory.glob("image-b.layer-*.png")))
        chain = json.loads((self.directory / "image-b.progressive.json").read_text())
        self.assertEqual(chain["generation_execution_count"], 5)
        self.assertEqual(chain["chain_seed"], 987)

    def test_source_chain_uses_same_engine_for_all_three_renderers(self):
        for engine in (settings.engine_1_id, settings.engine_2_id, settings.engine_3_id):
            with self.subTest(engine=engine):
                self.engine = engine
                self.output.engine_id = engine
                self.directory = self.root / "ABCDEF-123456" / "backgrounds" / engine
                self.directory.mkdir(parents=True, exist_ok=True)
                client = FakeClient(self.directory)
                self.assertEqual(self.run_chain(client), (True, 1))
                self.assertIsNone(client.calls[0]["source"])
                for layer_id in (2, 3, 4):
                    source = client.calls[layer_id - 1]["source"]
                    self.assertEqual(source.parent, client.calls[0]["scratch"])
                    previous = self.chain_state()["accepted_layers"][str(layer_id - 1)]
                    self.assertEqual(client.calls[layer_id - 1]["source_sha"], previous["sha256"])

    def test_budget_never_submits_execution_ten(self):
        client = FakeClient(self.directory, fail_layer=2, fail_times=20)
        self.assertEqual(self.run_chain(client), (False, 0))
        self.assertEqual(len(client.calls), 9)
        self.assertEqual(json.loads((self.directory / "image-b.progressive.json").read_text())[
            "generation_execution_count"], 9)
        self.assertFalse((self.directory / "image-b.png").exists())

    def test_layer_count_is_always_four_regardless_of_prompt_length_or_complexity(self):
        names = ["foundation", "identity_and_motifs", "depth_and_finish", "final_integration"]
        for engine in (settings.engine_1_id, settings.engine_2_id, settings.engine_3_id):
            for variant in ("short", "long", "no_motif", "many_motifs"):
                with self.subTest(engine=engine, variant=variant):
                    source = document()
                    if variant == "short":
                        source["brief"].update(theme="soft geometry", background_inspiration="soft geometry",
                                               theme_reference_treatment="")
                        source["directions"][0]["direction"]["positive_prompt"] = "soft geometry"
                    elif variant == "long":
                        source["brief"]["creative_description"] = "layered celebration " * 30
                    elif variant == "no_motif":
                        source["brief"].update(theme="quiet celebration", background_inspiration="soft colour fields",
                                               theme_reference_treatment="")
                        source["directions"][0]["direction"]["positive_prompt"] = "soft colour fields"
                    else:
                        source["brief"]["theme_reference_treatment"] = "layered arcs, rings, and fine lines"
                    spec = build_candidate_spec(source, engine, self.direction)
                    plan = build_layer_plan(spec)
                    self.assertEqual([layer.layer_id for layer in plan.layers], [1, 2, 3, 4])
                    self.assertEqual([layer.name for layer in plan.layers], names)

    def test_layer_two_runs_without_inventing_missing_motifs(self):
        source = document()
        source["brief"].update(theme="quiet celebration", background_inspiration="soft colour fields",
                               theme_reference_treatment="")
        source["directions"][0]["direction"]["positive_prompt"] = "soft colour fields"
        client = FakeClient(self.directory)
        with patch.object(settings, "programme_data_path", self.root), \
             patch("app.services.image_execution.ComfyUIClient", return_value=client), \
             patch("app.services.image_execution._workflow_dimensions", return_value=(16, 24)), \
             patch("app.services.image_execution.update_output"):
            self.assertEqual(asyncio.run(_attempt_progressive_output(
                state=SimpleNamespace(), document=source, output=self.output,
                reference_number="ABCDEF-123456")), (True, 1))
        self.assertEqual([call["layer"] for call in client.calls], [1, 2, 3, 4])
        spec = build_candidate_spec(source, self.engine, self.direction)
        identity = compile_layer_prompt(spec, build_layer_plan(spec).layers[1], 1)
        self.assertNotIn("spiderweb", identity.positive.casefold())

    def test_foundation_and_identity_introduce_structured_requirements_in_order(self):
        source = document_for(CASES[1])
        source["brief"].update(background_inspiration="abstract celebration background",
                               theme_reference_treatment="small repeated circular forms",
                               visual_semantics={"motif_descriptors": ["small repeated circular forms"],
                                                 "atmosphere_descriptors": ["warm celebratory"]})
        source["directions"][0]["direction"].update(
            composition_strategy="radial composition around a central visual mass",
            focal_strategy="central focal placement", depth_strategy="layers recede lower right",
            border_or_perimeter_strategy="open perimeter at right edge",
            title_safe_region_strategy="quiet upper right area",
            programme_safe_region_strategy="quiet lower left area")
        for engine in (settings.engine_1_id, settings.engine_2_id, settings.engine_3_id):
            with self.subTest(engine=engine):
                spec = build_candidate_spec(source, engine, "B")
                layers = build_layer_plan(spec).layers
                foundation = compile_layer_prompt(spec, layers[0], 1)
                identity = compile_layer_prompt(spec, layers[1], 1)
                finish = compile_layer_prompt(spec, layers[2], 1)
                def active(compiled):
                    return " ".join(filter(None, (compiled.positive if engine == settings.engine_1_id else "",
                                                   compiled.clip_l, compiled.clip_g, compiled.t5))).casefold()
                first, second, third = map(active, (foundation, identity, finish))
                for cue in ("abstract celebration background", "radial", "central"):
                    self.assertIn(cue, first)
                for cue in ("depth", "perimeter", "upper right", "lower left", "small repeated"):
                    self.assertNotIn(cue, first)
                    self.assertIn(cue, second)
                self.assertNotIn("warm celebratory", second)
                self.assertIn("warm celebratory", third)

    def test_integration_preserves_finish_channels_for_every_engine(self):
        source = document_for(CASES[1])
        source["brief"].update(background_inspiration="abstract celebration background",
                               visual_semantics={"motif_descriptors": ["small repeated circular forms"],
                                                 "atmosphere_descriptors": ["warm celebratory"]})
        source["directions"][0]["direction"].update(
            composition_strategy="diagonal flow with left-heavy visual mass",
            focal_strategy="upper left focal structure", depth_strategy="receding layers",
            border_or_perimeter_strategy="open perimeter", title_safe_region_strategy="quiet upper right",
            programme_safe_region_strategy="quiet lower left")
        for engine in (settings.engine_1_id, settings.engine_2_id, settings.engine_3_id):
            with self.subTest(engine=engine):
                spec = build_candidate_spec(source, engine, "B")
                layers = build_layer_plan(spec).layers
                third = compile_layer_prompt(spec, layers[2], 1)
                fourth = compile_layer_prompt(spec, layers[3], 1)
                for channel in (("positive",) if engine == settings.engine_1_id else
                                ("clip_l", "clip_g") if engine == settings.engine_2_id else
                                ("clip_l", "clip_g", "t5")):
                    self.assertIn(getattr(third, channel), getattr(fourth, channel))

    def test_final_layer_retry_keeps_source_and_final_absent_until_pass(self):
        client = FakeClient(self.directory, fail_layer=4, fail_times=1)
        self.assertEqual(self.run_chain(client), (True, 1))
        self.assertEqual([call["layer"] for call in client.calls], [1, 2, 3, 4, 4])
        self.assertEqual(client.calls[3]["source_sha"], client.calls[4]["source_sha"])
        self.assertFalse(client.calls[3]["final_exists"])
        self.assertFalse(client.calls[4]["final_exists"])
        self.assertTrue((self.directory / "image-b.png").is_file())

    def test_restart_uses_separate_final_attempt_budget(self):
        with self.assertRaises(ComfyUIError):
            self.run_chain(FakeClient(self.directory, stop_layer=3))
        chain_path = self.directory / "image-b.progressive.json"
        chain = self.chain_state()
        for number in range(3, 7):
            chain["executions"].append({"number": number, "layer_id": 3,
                                        "seed": chain["chain_seed"], "status": "failed",
                                        "is_replay": False, "is_final": False})
        chain["generation_execution_count"] = 6
        chain["intermediate_execution_count"] = 6
        write_json(chain_path, chain)
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual(self.chain_state()["generation_execution_count"], 10)

    def test_exactly_four_remaining_executions_complete_rebuild(self):
        with self.assertRaises(ComfyUIError):
            self.run_chain(FakeClient(self.directory, stop_layer=3))
        chain_path = self.directory / "image-b.progressive.json"
        chain = self.chain_state()
        for number in range(3, 6):
            chain["executions"].append({"number": number, "layer_id": 3,
                                        "seed": chain["chain_seed"], "status": "failed",
                                        "is_replay": False, "is_final": False})
        chain["generation_execution_count"] = 5
        chain["intermediate_execution_count"] = 5
        write_json(chain_path, chain)
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["execution"] for call in resumed.calls], [6, 7, 8, 9])
        self.assertEqual(self.chain_state()["generation_execution_count"], 9)

    def test_successful_canvas_has_one_durable_image_write_and_no_temp_path_metadata(self):
        from app.services import image_execution as execution
        from app.services.atomic import write_bytes as atomic_write_bytes

        client = FakeClient(self.directory)
        with patch.object(execution, "write_bytes", wraps=atomic_write_bytes) as writes:
            self.assertEqual(self.run_chain(client), (True, 1))
        self.assertEqual([call.args[0] for call in writes.call_args_list],
                         [self.directory / "image-b.png"])
        self.assertEqual(list(self.directory.glob("*.png")), [self.directory / "image-b.png"])
        for path in self.directory.glob("*.json"):
            self.assertNotIn("programme-canvas-", path.read_text())
        self.assertEqual([entry["layer_id"] for entry in self.chain_state()["executions"]],
                         [1, 2, 3, 4])

    def test_restart_rebuilds_from_layer_one_after_canvas_loss(self):
        first = FakeClient(self.directory, stop_layer=3)
        with self.assertRaises(ComfyUIError):
            self.run_chain(first)
        self.assertEqual([call["layer"] for call in first.calls], [1, 2, 3])
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual([call["execution"] for call in resumed.calls], [3, 4, 5, 6])
        self.assertEqual(resumed.calls[0]["seed"], self.chain_state()["chain_seed"])

    def test_legacy_intermediate_pixels_are_not_reused_after_restart(self):
        first = FakeClient(self.directory, stop_layer=3)
        with self.assertRaises(ComfyUIError):
            self.run_chain(first)
        (self.directory / "image-b.layer-2.png").write_bytes(b"corrupt")
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual(resumed.calls[0]["layer"], 1)
        self.assertFalse((self.directory / "image-b.layer-2.png").exists())

    def test_in_flight_layer_reuses_reserved_execution_after_restart(self):
        first = FakeClient(self.directory, stop_layer=3)
        with self.assertRaises(ComfyUIError):
            self.run_chain(first)
        chain_path = self.directory / "image-b.progressive.json"
        chain = json.loads(chain_path.read_text())
        self.assertEqual(chain["generation_execution_count"], 2)
        chain["generation_execution_count"] = 3
        chain["intermediate_execution_count"] = 3
        chain["executions"].append({"number": 3, "layer_id": 3,
                                    "seed": chain["chain_seed"], "status": "reserved",
                                    "is_replay": False, "is_final": False})
        write_json(chain_path, chain)
        write_json(self.directory / "image-b.layer-3.json", {
            "status": "prepared", "generation_execution_number": 3,
            "layer_id": 3, "seed": chain["chain_seed"], "attempt_count": 1,
            "request_id": "recover-3",
        })
        resumed = FakeClient(self.directory)
        self.assertEqual(self.run_chain(resumed), (True, 1))
        self.assertEqual([call["layer"] for call in resumed.calls], [1, 2, 3, 4])
        self.assertEqual(resumed.calls[0]["seed"], chain["chain_seed"])
        self.assertEqual(json.loads(chain_path.read_text())["generation_execution_count"], 7)

    def test_plan_and_prompts_activate_future_dimensions_cumulatively(self):
        source = document()
        source["brief"].update(audience_context="families", lighting_language="warm diffuse light",
                               material_language="matte paper", texture_language="soft grain")
        spec = build_candidate_spec(source, self.engine, self.direction)
        layers = build_layer_plan(spec).layers
        self.assertEqual(len(layers), 4)
        self.assertEqual(build_layer_plan(spec), build_layer_plan(spec))
        self.assertEqual(build_layer_plan(spec).candidate_spec_sha256, spec.spec_sha256)
        self.assertTrue(all(set(previous.active_dimensions) <= set(current.active_dimensions)
                            for previous, current in zip(layers, layers[1:])))
        first = compile_layer_prompt(spec, layers[0], 1)
        second = compile_layer_prompt(spec, layers[1], 1)
        third = compile_layer_prompt(spec, layers[2], 1)
        self.assertNotIn("Motif:", first.positive)
        self.assertIn("Motif:", second.positive)
        self.assertIn("Atmosphere:", third.positive)
        self.assertIn("Audience:", third.positive)
        self.assertIn("Lighting:", third.positive)
        self.assertIn("Materials:", third.positive)
        self.assertIn("Texture:", third.positive)
        self.assertIn("Palette:", first.positive)
        self.assertIn("Palette:", second.positive)
        self.assertEqual(second.positive.count("Palette:"), 1)
        self.assertLessEqual(len(first.clip_g.split()), 60)
        self.assertLessEqual(len(second.clip_g.split()), 60)
        projected = validation_design(spec.visual_design, layers[0])
        self.assertFalse(projected["visual_semantics"]["motif_descriptors"])
        self.assertEqual(projected["characters_prohibited"], spec.visual_design["characters_prohibited"])
        second_design = validation_design(spec.visual_design, layers[1])
        self.assertFalse(second_design["visual_semantics"]["atmosphere_descriptors"])
        self.assertEqual(second_design["visual_semantics"]["motif_descriptors"],
                         spec.visual_design["visual_semantics"]["motif_descriptors"])
        third_design = validation_design(spec.visual_design, layers[2])
        self.assertEqual(third_design["visual_semantics"]["atmosphere_descriptors"],
                         spec.visual_design["visual_semantics"]["atmosphere_descriptors"])

    def test_native_engine_workflows_encode_previous_pixels_without_masks(self):
        for engine in (settings.engine_1_id, settings.engine_2_id, settings.engine_3_id):
            with self.subTest(engine=engine):
                spec = build_candidate_spec(document(), engine, self.direction)
                layers = build_layer_plan(spec).layers
                for layer in layers:
                    compiled = compile_layer_prompt(spec, layer, 1)
                    workflow = build_workflow(engine, compiled.positive, compiled.negative,
                                              123, "test/progressive", compiled_prompt=compiled,
                                              template_image="verified-input.png" if layer.layer_id > 1 else None,
                                              denoise=layer.denoise)
                    self.assertEqual("90" in workflow, layer.layer_id > 1)
                    self.assertEqual("91" in workflow, layer.layer_id > 1)
                    self.assertNotIn("94", workflow)
                    if layer.layer_id > 1:
                        self.assertEqual(workflow["90"]["inputs"]["image"], "verified-input.png")
                        if engine == settings.engine_1_id:
                            self.assertEqual(workflow["92"]["inputs"]["denoise"], layer.denoise)
                            self.assertEqual(workflow["11"]["inputs"]["latent_image"], ["91", 0])
                        else:
                            self.assertEqual(workflow["3"]["inputs"]["denoise"], layer.denoise)
                            self.assertEqual(workflow["3"]["inputs"]["latent_image"], ["91", 0])
                if engine == settings.engine_2_id:
                    self.assertTrue(all(len(compile_layer_prompt(spec, layer, 1).clip_g.split()) <= 60
                                        for layer in layers))
                if engine == settings.engine_3_id:
                    self.assertTrue(all(compile_layer_prompt(spec, layer, 1).t5 for layer in layers))
                    self.assertTrue(all(len(compile_layer_prompt(spec, layer, 1).clip_g.split()) <= 75
                                        for layer in layers))
                    self.assertIn("Event context:", compile_layer_prompt(spec, layers[0], 1).clip_g)
                    self.assertIn("Atmosphere:", compile_layer_prompt(spec, layers[2], 1).clip_g)

    def test_long_retry_prompts_preserve_active_cues_within_encoder_budgets(self):
        source = document()
        source["brief"].update(
            audience_context="multi generation families and professional guests with a broad age range",
            lighting_language="warm diffuse volumetric lighting with gentle atmospheric perspective",
            material_language="matte textured paper and brushed metal finishing",
            texture_language="fine tactile grain with delicate layered detailing",
        )
        source["directions"][0]["direction"]["composition_strategy"] = (
            "asymmetric layered skyline with sweeping diagonal movement and richly detailed foreground bands")
        for engine, limit in ((settings.engine_2_id, 60), (settings.engine_3_id, 75)):
            with self.subTest(engine=engine):
                spec = build_candidate_spec(source, engine, self.direction)
                layers = build_layer_plan(spec).layers
                for layer in layers:
                    compiled = compile_layer_prompt(spec, layer, 2, "MOTIF_DRIFT: missing motif")
                    self.assertLessEqual(len(compiled.clip_g.split()), limit)
                    self.assertIn("Palette:", compiled.clip_g)
                    if layer.layer_id >= 2:
                        self.assertIn("spiderweb", compiled.clip_g)

    def test_sdxl_progressive_spatial_signature_survives_compaction(self):
        source = document_for(CASES[1])
        direction = source["directions"][0]["direction"]
        direction.update(composition_strategy="diagonal sweep from upper left",
                         focal_strategy="lower right focal mass",
                         depth_strategy="receding layered depth",
                         border_or_perimeter_strategy="broken outer perimeter",
                         title_safe_region_strategy="calm upper centre",
                         programme_safe_region_strategy="calm lower left")
        spec = build_candidate_spec(source, "sdxl-1-0", "B")
        for layer in build_layer_plan(spec).layers[1:3]:
            for attempt, reason in ((1, ""), (9, "TREATMENT_DRIFT: missing movement")):
                prompt = compile_layer_prompt(spec, layer, attempt, reason)
                active = prompt.clip_g.casefold()
                workflow = build_workflow("sdxl-1-0", prompt.positive, prompt.negative,
                                          123, "test/spatial-layer", compiled_prompt=prompt)
                self.assertEqual(workflow["16"]["inputs"]["text_g"], prompt.clip_g)
                self.assertLessEqual(len(active.split()), 60)
                for cue in ("diagonal", "lower right", "receding", "broken outer",
                            "upper centre", "lower left"):
                    self.assertIn(cue, active)

    def test_sdxl_relational_contract_survives_layers_retries_and_workflow(self):
        source = document_for(CASES[0])
        source["brief"].update(background_inspiration="Abstract geometric forms",
                               grill_me_context={"reference_detected": True,
                                                 "reference_name": "Masked Hero",
                                                 "generation_constraints": ["No characters"]})
        base = source["directions"][0]["direction"]
        directions = []
        for direction_id, composition, focal, depth, perimeter, title, programme in (
            ("A", "diagonal traversal from lower-left toward upper-right with primary visual mass concentrated on the left",
             "highest contrast focal point in lower-right", "foreground concentrated on the left, forms becoming softer and smaller toward the right",
             "open perimeter", "quiet upper-right", "quiet lower-right"),
            ("B", "diagonal traversal from upper-right toward lower-left with primary visual mass concentrated on the right",
             "upper-left focal point", "foreground on the right; forms recede toward the left",
             "framed perimeter", "quiet upper-left", "quiet lower-centre"),
            ("C", "asymmetric horizontal traversal with primary visual mass concentrated on the lower-right",
             "off-centre lower-right focal point", "layered foreground to background depth",
             "softened perimeter", "quiet upper-left", "quiet lower-right"),
        ):
            directions.append({"direction": {**base, "direction_id": direction_id,
                "composition_strategy": composition, "focal_strategy": focal,
                "depth_strategy": depth, "border_or_perimeter_strategy": perimeter,
                "title_safe_region_strategy": title,
                "programme_safe_region_strategy": programme}})
        source["directions"] = directions
        expected = {
            "A": ("lower left→upper right", "mass left", "focal lower right", "depth recedes right",
                  "perimeter open", "title quiet upper right", "programme quiet lower right"),
            "B": ("upper right→lower left", "mass right", "focal upper left", "depth recedes left",
                  "perimeter framed", "title quiet upper left", "programme quiet lower centre"),
            "C": ("flow horizontal", "mass lower right", "focal lower right", "depth foreground→background",
                  "perimeter softened", "title quiet upper left", "programme quiet lower right"),
        }
        contracts = {}
        for direction_id in expected:
            spec = build_candidate_spec(source, "sdxl-1-0", direction_id)
            contracts[direction_id] = _sdxl_spatial_contract(spec)
            for layer in build_layer_plan(spec).layers[1:]:
                for attempt, reason in ((1, ""), (9, "PALETTE_OFF"),
                                        (9, "PALETTE_ROLE_DRIFT"), (9, "PRIMARY_MISSING"),
                                        (9, "SECONDARY_MISSING"), (9, "HUMAN"),
                                        (9, "CHARACTER"), (9, "TEXT_OR_LOGO"),
                                        (9, "TREATMENT_DRIFT")):
                    compiled = compile_layer_prompt(spec, layer, attempt, reason)
                    workflow = build_workflow("sdxl-1-0", compiled.positive, compiled.negative,
                                              123, "test/relational", compiled_prompt=compiled)
                    active = workflow["16"]["inputs"]["text_g"].casefold()
                    self.assertLessEqual(len(active.split()), 60)
                    for cue in expected[direction_id]:
                        self.assertIn(cue, active)
                    self.assertNotIn("masked hero", active)
                    self.assertEqual(active, compiled.clip_g.casefold())
        self.assertEqual(len(set(contracts.values())), 3)

    def test_sdxl_progressive_unknown_spatial_vocabulary_is_source_derived(self):
        source = document_for(CASES[1])
        source["directions"][0]["direction"].update(
            composition_strategy="visual activity travels from one side toward a distant opening",
            focal_strategy="strongest visual emphasis gathered beside the principal opening",
            depth_strategy="large forms overlap progressively with smaller distant structures",
            border_or_perimeter_strategy="decorative structure dissipates toward the boundaries",
            title_safe_region_strategy="restrained activity surrounding the heading area",
            programme_safe_region_strategy="reduced activity around the information area",
        )
        spec = build_candidate_spec(source, "sdxl-1-0", "B")
        compiled = compile_layer_prompt(spec, build_layer_plan(spec).layers[1], 1)
        active = compiled.clip_g.casefold()
        for cue in ("distant opening", "strongest principal opening", "large distant structures",
                    "decorative the boundaries", "restrained calm area", "reduced calm area"):
            self.assertIn(cue, active)
        self.assertLessEqual(len(active.split()), 60)
        self.assertNotIn("heading", active)
        self.assertNotIn("information", active)

    def test_short_spatial_labels_and_viewpoint_reach_sdxl_workflow(self):
        source = document_for(CASES[1])
        cases = (
            ("A", "Diverging Energy Waves", "Dynamic Central Form", "Receding Spatial Layers",
             "Abstract Edge Patterns", "Top Calm Area", "Bottom Calm Area",
             ("diverging", "focal central", "title quiet top", "programme quiet bottom")),
            ("B", "Asymmetric Cluster with Diagonals", "Upper Left Focal Mass", "receding",
             "Open Perimeter with Textured Edge", "Bottom Calm Area", "Right Calm Area",
             ("diagonal", "mass upper left", "focal upper left", "perimeter open",
              "title quiet bottom", "programme quiet right")),
            ("C", "asymmetric cluster with active right side and frontal viewpoint",
             "lower right focal point", "receding layers", "framed perimeter",
             "top calm region", "bottom calm region",
             ("focal lower right", "viewpoint frontal", "perimeter framed",
              "title quiet top", "programme quiet bottom")),
        )
        source["directions"] = [{"direction": {**source["directions"][0]["direction"],
            "direction_id": direction_id, "composition_strategy": composition,
            "focal_strategy": focal, "depth_strategy": depth,
            "border_or_perimeter_strategy": perimeter,
            "title_safe_region_strategy": title,
            "programme_safe_region_strategy": programme}}
            for direction_id, composition, focal, depth, perimeter, title, programme, _ in cases]
        normal_expected = {
            "A": ("diverging", "focal central", "quiet top/bottom"),
            "B": ("diagonal", "focal upper left", "perimeter open", "quiet bottom/right"),
            "C": ("focal lower right", "viewpoint frontal", "perimeter framed", "quiet top/bottom"),
        }
        for direction_id, *_fields, expected in cases:
            spec = build_candidate_spec(source, "sdxl-1-0", direction_id)
            normal = compile_candidate_prompt(spec, 1, concise=True)
            normal_workflow = build_workflow("sdxl-1-0", normal.positive, normal.negative,
                                             123, "test/short-spatial-normal", compiled_prompt=normal)
            normal_text_g = " ".join(normal_workflow["16"]["inputs"][key]
                                     for key in ("text_l", "text_g")).casefold().replace("-", " ")
            for cue in normal_expected[direction_id]:
                self.assertIn(cue, normal_text_g)
            for layer in build_layer_plan(spec).layers:
                compiled = compile_layer_prompt(spec, layer, 1)
                workflow = build_workflow("sdxl-1-0", compiled.positive, compiled.negative,
                                          123, "test/short-spatial", compiled_prompt=compiled)
                text_g = workflow["16"]["inputs"]["text_g"].casefold()
                self.assertLessEqual(len(text_g.split()), 60)
                if layer.layer_id >= 2:
                    for cue in expected:
                        self.assertIn(cue, text_g)
                else:
                    self.assertIn("focal", text_g)
        self.assertIn("frontal viewpoint", _spatial_instruction({
            "composition_strategy": "frontal viewpoint", "focal_strategy": "",
            "depth_strategy": ""}))
        self.assertNotIn("oblique viewpoint", _spatial_instruction({
            "composition_strategy": "frontal viewpoint", "focal_strategy": "",
            "depth_strategy": ""}))

    def test_vision_unavailable_retries_preserve_sdxl_semantic_conditioning(self):
        source = document_for(CASES[1])
        source["directions"][0]["direction"].update(
            composition_strategy="diagonal flow from lower-left toward upper-right",
            focal_strategy="upper-left focal point with frontal viewpoint",
            depth_strategy="foreground recedes toward the right",
            border_or_perimeter_strategy="open perimeter",
            title_safe_region_strategy="quiet top area",
            programme_safe_region_strategy="quiet bottom area")
        spec = build_candidate_spec(source, "sdxl-1-0", "B")
        layer = build_layer_plan(spec).layers[1]
        initial = compile_layer_prompt(spec, layer, 1)
        unavailable = compile_layer_prompt(spec, layer, 2, "VISION_UNAVAILABLE: Vision check unavailable: ValueError")
        for field in ("positive", "clip_l", "clip_g", "negative"):
            self.assertEqual(getattr(unavailable, field), getattr(initial, field), field)
        self.assertEqual(unavailable.spec_sha256, initial.spec_sha256)
        self.assertEqual(unavailable.failure_category, "GENERATION_FAILURE")
        workflow = build_workflow("sdxl-1-0", unavailable.positive, unavailable.negative,
                                  123, "test/vision-unavailable", compiled_prompt=unavailable)
        self.assertEqual(workflow["16"]["inputs"]["text_g"], initial.clip_g)
        palette = compile_layer_prompt(spec, layer, 4, "PALETTE_ROLE_DRIFT",
                                       failure_history={"counts": {"VISION_UNAVAILABLE": 2}})
        self.assertEqual(palette.spec_sha256, initial.spec_sha256)
        for cue in ("lower left→upper right", "focal upper left", "viewpoint frontal",
                    "depth recedes right", "perimeter open", "title quiet top",
                    "programme quiet bottom"):
            self.assertIn(cue, palette.clip_g.casefold())

    def test_explicit_motif_topology_survives_progressive_sdxl_conditioning(self):
        for motif, treatment, identity_cue in (
            ("wing-like geometric motifs, small and distributed as secondary accents",
             "Wing-like geometry stays in the background pattern", "wing-like"),
            ("circular mechanical energy details, distributed as small secondary background accents",
             "Circular shapes stay part of the background pattern", "mechanical"),
        ):
            with self.subTest(motif=motif):
                source = document_for(CASES[1])
                source["brief"].update(
                    background_inspiration="Abstract geometric background",
                    visual_semantics={"motif_descriptors": [motif]},
                    theme_reference_treatment=treatment,
                    grill_me_context={"reference_detected": True, "reference_name": "Masked Hero",
                                      "generation_constraints": ["No characters"]},
                )
                spec = build_candidate_spec(source, "sdxl-1-0", "B")
                identity = compile_layer_prompt(spec, build_layer_plan(spec).layers[1], 1)
                workflow = build_workflow("sdxl-1-0", identity.positive, identity.negative,
                                          123, "test/motif-topology", compiled_prompt=identity)
                text_g = workflow["16"]["inputs"]["text_g"].casefold()
                for cue in (identity_cue, "small", "distributed", "secondary"):
                    self.assertIn(cue, text_g)
                self.assertNotIn("masked hero", text_g)
                self.assertIn("literal masked hero", identity.negative.casefold())
                self.assertLessEqual(len(text_g.split()), 60)

    def test_tight_sdxl_budget_keeps_source_subject_noun_phrase(self):
        source = document_for(CASES[1])
        source["brief"].update(
            background_inspiration=("A red and gold futuristic abstract birthday background with "
                                    "geometric mechanical shapes and circular energy patterns"),
            primary_colour="red", secondary_colour="gold",
            visual_semantics={"motif_descriptors": ["geometric mechanical shapes",
                                                    "circular energy patterns"]},
            grill_me_context={"generation_constraints": ["No characters"]},
        )
        source["directions"][0]["direction"].update(
            composition_strategy="asymmetric horizontal flow with visual mass left-heavy",
            focal_strategy="upper right focal point with frontal viewpoint",
            depth_strategy="shallow layered depth", border_or_perimeter_strategy="open perimeter",
            title_safe_region_strategy="quiet left side", programme_safe_region_strategy="quiet lower area")
        spec = build_candidate_spec(source, "sdxl-1-0", "B")
        compiled = compile_layer_prompt(spec, build_layer_plan(spec).layers[1], 1)
        text_g = compiled.clip_g.casefold()
        self.assertIn("abstract birthday background", text_g)
        self.assertIn("primary red", text_g)
        self.assertIn("secondary gold", text_g)
        self.assertIn("viewpoint frontal", text_g)
        self.assertLessEqual(len(text_g.split()), 60)

    def test_sdxl_verbose_direction_fallback_keeps_late_spatial_cues_and_character_safety(self):
        source = document_for(CASES[0])
        source["brief"].update(background_inspiration="Abstract distributed geometric forms",
                               grill_me_context={"reference_detected": True,
                                                 "reference_name": "Night Guardian",
                                                 "generation_constraints": ["No characters"]})
        direction = source["directions"][0]["direction"]
        direction.update(composition_strategy="asymmetric diagonal movement through layered forms",
                         focal_strategy="main visual structure concentrated toward lower right",
                         depth_strategy="clear foreground to middle ground to far receding background",
                         border_or_perimeter_strategy="irregular broken frame along outer edges",
                         title_safe_region_strategy="integrated low detail breathing room across upper centre",
                         programme_safe_region_strategy="integrated low detail breathing room across lower left")
        spec = build_candidate_spec(source, "sdxl-1-0", "B")
        layer = build_layer_plan(spec).layers[1]
        prompt = compile_layer_prompt(spec, layer, 9, "HUMAN")
        active = prompt.clip_g.casefold()
        self.assertLessEqual(len(active.split()), 60)
        for cue in ("asymmetric diagonal", "lower right", "foreground receding",
                    "irregular broken", "upper centre", "lower left"):
            self.assertIn(cue, active)
        self.assertIn("no people", active)
        self.assertIn("Correction:", prompt.clip_g)
        self.assertIn("human figures", prompt.negative)

    def test_reference_motif_remains_distinct_from_literal_source(self):
        source = document_for(CASES[0])
        source["brief"].update(
            background_inspiration="Abstract black and yellow forms with small distributed bat-like motifs",
            theme_reference_treatment="Angular comic forms and distributed bat-like abstract motifs",
            visual_semantics={"motif_descriptors": ["small distributed bat-like abstract motifs"]},
            grill_me_context={"reference_detected": True, "reference_name": "Night Guardian",
                              "generation_constraints": ["No characters"]},
        )
        spec = build_candidate_spec(source, self.engine, self.direction)
        layers = build_layer_plan(spec).layers
        foundation = compile_layer_prompt(spec, layers[0], 1)
        identity = compile_layer_prompt(spec, layers[1], 1)
        self.assertNotIn("bat-like", foundation.clip_g.casefold())
        self.assertIn("bat-like", identity.clip_g.casefold())
        self.assertIn("literal night guardian depiction", identity.negative.casefold())
        self.assertNotIn("literal bat depiction", identity.negative.casefold())

    def test_upload_uses_verified_png_and_safe_remote_basename(self):
        path = self.root / "accepted.png"
        Image.new("RGB", (16, 24), "blue").save(path)
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        client = ComfyUIClient()

        class Response:
            def json(self):
                return {"name": f"programme-studio-{sha[:32]}.png", "subfolder": "", "type": "input"}

        async def request(method, endpoint, **kwargs):
            self.assertEqual((method, endpoint), ("POST", "/upload/image"))
            self.assertEqual(kwargs["files"]["image"][1], path.read_bytes())
            self.assertEqual(kwargs["data"]["type"], "input")
            return Response()

        with patch.object(client, "request", side_effect=request), \
             patch("app.services.comfyui_client._workflow_dimensions", return_value=(16, 24)):
            remote = asyncio.run(client.upload_accepted_layer(path, sha, self.engine))
        self.assertEqual(remote, f"programme-studio-{sha[:32]}.png")
        with self.assertRaisesRegex(ComfyUIError, "SHA-256"):
            asyncio.run(client.upload_accepted_layer(path, "0" * 64, self.engine))
        asyncio.run(client.http.aclose())

    def test_intermediate_palette_drift_is_rejected_without_recolouring(self):
        spec = build_candidate_spec(document(), self.engine, self.direction)
        layer = build_layer_plan(spec).layers[0]
        candidate = self.directory / "image-b.download.part"
        Image.new("RGB", (16, 24), "blue").save(candidate, format="PNG")
        image_path = self.directory / "image-b.layer-1.png"
        record = {"reference_number": "ABCDEF-123456", "engine_id": self.engine,
                  "direction_id": self.direction, "attempt_count": 1}
        error = ValueError("PALETTE_OFF: unrelated colour mass")
        error.diagnostics = {"validation": {"decision": "rejected", "failure_category": "PALETTE_OFF"},
                             "off_palette_ratio": .2}
        with patch("app.services.comfyui_client.load_prompts_document", return_value=document()), \
             patch("app.services.comfyui_client.compare_directions_metrics", return_value={"similarity": 0}), \
             patch("app.services.comfyui_client.assess_subject_adherence", return_value=None), \
             patch("app.services.comfyui_client.validate_background", side_effect=error), \
             patch("app.services.comfyui_client._recoverable_palette_error", return_value=True), \
             patch("app.services.comfyui_client._palette_recovery_source_is_eligible", return_value=True), \
             patch("app.services.comfyui_client._palette_only_recovery") as recovery:
            with self.assertRaises(ComfyUIError):
                ComfyUIClient()._validate_downloaded_candidate(
                    record, False, image_path, candidate, {}, ("royal blue", "red"), layer)
        recovery.assert_not_called()
        self.assertFalse(image_path.exists())
        self.assertFalse((self.directory / "image-b.layer-1.attempt-01.rejected.png").exists())
        self.assertIsNone(record["rejected_image_path"])

    def test_final_progressive_rejection_retains_inspectable_preview(self):
        spec = build_candidate_spec(document(), self.engine, self.direction)
        layer = build_layer_plan(spec).layers[3]
        candidate = self.directory / "image-b.download.part"
        Image.new("RGB", (16, 24), "blue").save(candidate, format="PNG")
        image_path = self.directory / "image-b.png"
        record = {"reference_number": "ABCDEF-123456", "engine_id": self.engine,
                  "direction_id": self.direction, "attempt_count": 2}
        error = ValueError("PALETTE_OFF: unrelated colour mass")
        error.diagnostics = {"validation": {"decision": "rejected", "failure_category": "PALETTE_OFF"},
                             "off_palette_ratio": .2}
        with patch("app.services.comfyui_client.load_prompts_document", return_value=document()), \
             patch("app.services.comfyui_client.compare_directions_metrics", return_value={"similarity": 0}), \
             patch("app.services.comfyui_client.assess_subject_adherence", return_value=None), \
             patch("app.services.comfyui_client.validate_background", side_effect=error):
            with self.assertRaises(ComfyUIError):
                ComfyUIClient()._validate_downloaded_candidate(
                    record, True, image_path, candidate, {}, ("royal blue", "red"), layer,
                    final_layer=True)
        preview = self.directory / "image-b.attempt-02.rejected.png"
        self.assertTrue(preview.is_file())
        self.assertEqual(record["rejected_image_path"], str(preview))
        self.assertFalse(image_path.exists())

    def test_intermediate_hard_failures_never_create_accepted_source(self):
        spec = build_candidate_spec(document(), self.engine, self.direction)
        layer = build_layer_plan(spec).layers[1]
        for category in ("HUMAN", "CHARACTER", "TEXT_OR_LOGO", "DENSE_SAFE_REGION"):
            with self.subTest(category=category):
                candidate = self.directory / "image-b.download.part"
                Image.new("RGB", (16, 24), "blue").save(candidate, format="PNG")
                image_path = self.directory / "image-b.layer-2.png"
                record = {"reference_number": "ABCDEF-123456", "engine_id": self.engine,
                          "direction_id": self.direction, "attempt_count": 1}
                error = ValueError(f"{category}: hard failure")
                error.diagnostics = {"validation": {"decision": "rejected", "failure_category": category}}
                with patch("app.services.comfyui_client.load_prompts_document", return_value=document()), \
                     patch("app.services.comfyui_client.compare_directions_metrics", return_value={"similarity": 0}), \
                     patch("app.services.comfyui_client.assess_subject_adherence", return_value=None), \
                     patch("app.services.comfyui_client.validate_background", side_effect=error):
                    with self.assertRaises(ComfyUIError):
                        ComfyUIClient()._validate_downloaded_candidate(
                            record, False, image_path, candidate, {}, ("royal blue", "red"), layer)
                self.assertFalse(image_path.exists())

    def test_client_records_layer_workflow_and_remote_source_filename(self):
        spec = build_candidate_spec(document(), self.engine, self.direction)
        layer = build_layer_plan(spec).layers[1]
        compiled = compile_layer_prompt(spec, layer, 1)
        client = ComfyUIClient()
        scratch = self.root / "working"
        scratch.mkdir()
        source = scratch / "image-b.layer-1.png"

        async def download(_history, _workflow, _record, _record_path, image_path):
            candidate = image_path.with_suffix(".download.part")
            Image.new("RGB", (16, 24), "blue").save(candidate, format="PNG")
            return {"filename": "remote.png", "type": "output"}, candidate

        def validate(_record, _retry, image_path, candidate, _descriptor, _palette,
                     passed_layer, _record_path, _peer_directory):
            self.assertEqual(passed_layer, layer)
            candidate.replace(image_path)
            return {"sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()}, None, False, None

        with patch.object(settings, "programme_data_path", self.root), \
             patch("app.services.comfyui_client.load_prompts_document", return_value=document()), \
             patch.object(client, "upload_accepted_layer", new=AsyncMock(return_value="verified-input.png")), \
             patch.object(client, "_submit_candidate", new=AsyncMock(return_value="prompt-1")), \
             patch.object(client, "_wait_for_generation", new=AsyncMock(return_value={})), \
             patch.object(client, "_download_candidate", side_effect=download), \
             patch.object(client, "_validate_downloaded_candidate", side_effect=validate):
            result = asyncio.run(client.generate_image(
                "ABCDEF-123456", self.engine, self.direction,
                compiled.positive, compiled.negative, compiled_prompt=compiled,
                spec_sha256=spec.spec_sha256, layer=layer,
                source_image_path=source, source_image_sha256="a" * 64,
                generation_execution_number=2, chain_seed_before=123, seed_override=123,
                working_directory=scratch))
        self.assertEqual(result["workflow"]["90"]["inputs"]["image"], "verified-input.png")
        self.assertEqual(result["workflow"]["3"]["inputs"]["denoise"], .55)
        self.assertEqual(result["generation_execution_number"], 2)
        self.assertEqual(result["source_image_sha256"], "a" * 64)
        self.assertTrue((scratch / "image-b.layer-2.png").is_file())
        self.assertFalse((self.directory / "image-b.layer-2.png").exists())
        self.assertIsNone(json.loads((self.directory / "image-b.layer-2.json").read_text())["source_image_path"])
        self.assertFalse((self.directory / "image-b.png").exists())
        asyncio.run(client.http.aclose())
