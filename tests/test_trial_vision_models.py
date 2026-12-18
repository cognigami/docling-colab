"""Offline diagnostic trials: real files/Pillow, fake CUDA and model APIs only."""

import base64
import contextlib
import copy
import hashlib
import io
import json
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch
from zipfile import ZipFile

from PIL import Image

from scripts import trial_vision_models as trial
from tests.test_extract_document import LocalFiles, module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root):
    return {
        str(path.relative_to(root)): (
            ("symlink", str(path.readlink()))
            if path.is_symlink()
            else None
            if path.is_dir()
            else path.read_bytes()
        )
        for path in root.rglob("*")
    }


def fake_torch():
    return module(
        "torch",
        float16="fake-float16",
        inference_mode=contextlib.nullcontext,
        cuda=SimpleNamespace(
            is_available=Mock(return_value=True),
            get_device_name=Mock(return_value="Tesla T4"),
            mem_get_info=Mock(return_value=(12_000, 16_000)),
            memory_allocated=Mock(return_value=2_000),
            memory_reserved=Mock(return_value=3_000),
            reset_peak_memory_stats=Mock(),
            max_memory_allocated=Mock(return_value=4_000),
            max_memory_reserved=Mock(return_value=5_000),
        ),
    )


class TrialFiles(LocalFiles):
    def setUp(self):
        super().setUp()
        self.inputs = self.root / "inputs"
        (self.inputs / "crops").mkdir(parents=True)
        (self.inputs / "drafts").mkdir()
        self.regions = []
        for index, name in enumerate(("first", "second"), 1):
            image_path = self.inputs / "crops" / f"{name}.png"
            with Image.new("RGB", (12, 8), color=(index, 2, 3)) as image:
                image.save(image_path)
            draft_path = self.inputs / "drafts" / f"{name}.txt"
            draft_path.write_text(f"untrusted Tower {name}\nretain this raw draft")
            self.regions.append(
                {
                    "id": name,
                    "source_page": index,
                    "crop_px": [0, 0, 12, 8],
                    "image": f"crops/{name}.png",
                    "size": [12, 8],
                    "draft": f"drafts/{name}.txt",
                    "image_sha256": sha(image_path),
                    "draft_sha256": sha(draft_path),
                }
            )
        self.manifest = self.inputs / "inputs.json"
        self.write_manifest()
        self.output = self.root / "trials"

    def write_manifest(self, regions=None):
        self.manifest.write_text(
            json.dumps(
                {
                    "source_sha256": "a" * 64,
                    "render_scale": 2.0,
                    "regions": self.regions if regions is None else regions,
                }
            )
        )


class ValidateInputsTests(TrialFiles):
    def test_validated_regions_keep_source_ids_order_hashes_and_drafts_unchanged(self):
        before = snapshot(self.root)
        self.assertEqual(trial.validate_inputs(self.manifest), self.regions)
        self.assertEqual(snapshot(self.root), before)

    def test_bad_later_region_blocks_model_loading_and_all_result_writes(self):
        cases = (
            ("duplicate", {"id": "first"}),
            ("unsafe_id", {"id": "../escape"}),
            ("traversal", {"image": "../second.png"}),
            ("absolute", {"draft": "/drafts/second.txt"}),
            ("wrong_name", {"image": "crops/first.png"}),
            ("image_hash", {"image_sha256": "0" * 64}),
            ("draft_hash", {"draft_sha256": "0" * 64}),
            ("dimensions", {"size": [8, 12]}),
        )
        for name, changed in cases:
            with self.subTest(name=name):
                regions = copy.deepcopy(self.regions)
                regions[1].update(changed)
                self.write_manifest(regions)
                before = snapshot(self.root)
                torch = fake_torch()
                api = Mock()
                api.model_info.return_value = SimpleNamespace(sha="test-sha")
                with (
                    patch.dict(
                        sys.modules,
                        {
                            "torch": torch,
                            "huggingface_hub": module(
                                "huggingface_hub", HfApi=Mock(return_value=api)
                            ),
                        },
                    ),
                    patch.object(trial, "load_adapter") as load,
                    self.assertRaises(ValueError),
                ):
                    trial.run(self.manifest, self.output, "qwen35_9b")
                load.assert_not_called()
                torch.cuda.is_available.assert_not_called()
                self.assertEqual(snapshot(self.root), before)
                self.assertFalse(self.output.exists())

    def test_empty_regions_are_rejected(self):
        self.write_manifest([])
        with self.assertRaises(ValueError):
            trial.validate_inputs(self.manifest)

    def test_file_symlink_is_rejected_even_when_hash_matches(self):
        path = self.inputs / self.regions[1]["draft"]
        external = self.root / "outside.txt"
        external.write_bytes(path.read_bytes())
        path.unlink()
        path.symlink_to(external)
        before = snapshot(self.root)
        with self.assertRaises(ValueError):
            trial.validate_inputs(self.manifest)
        self.assertEqual(snapshot(self.root), before)

    def test_image_format_and_decodability_are_checked_after_hash_validation(self):
        image_path = self.inputs / self.regions[1]["image"]
        for corrupt in (False, True):
            with self.subTest(corrupt=corrupt):
                if corrupt:
                    image_path.write_bytes(b"not an image")
                else:
                    with Image.new("RGB", (12, 8)) as image:
                        image.save(image_path, format="JPEG")
                self.regions[1]["image_sha256"] = sha(image_path)
                self.write_manifest()
                with self.assertRaises((OSError, ValueError)):
                    trial.validate_inputs(self.manifest)


class TrialRunTests(TrialFiles):
    def setUp(self):
        super().setUp()
        self.torch = fake_torch()
        self.api = Mock()
        self.api.model_info.return_value = SimpleNamespace(sha="reviewed-test-sha")
        self.api_type = Mock(return_value=self.api)
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "huggingface_hub": module("huggingface_hub", HfApi=self.api_type),
                },
            )
        )
        self.enterContext(
            patch.object(trial.importlib.metadata, "version", return_value="test")
        )
        self.adapter = Mock()
        self.load = self.enterContext(
            patch.object(trial, "load_adapter", return_value=self.adapter)
        )

    def test_each_model_loads_once_with_revision_and_preserves_all_raw_artifacts(self):
        for model in trial.MODELS:
            with self.subTest(model=model):
                self.load.reset_mock()
                self.api.model_info.reset_mock()
                self.adapter.reset_mock()
                responses = iter(("  raw Café first\n\n", "second unchanged\n"))

                def generate(image, prompt, tokens, seconds, responses=responses):
                    index = self.adapter.generate.call_count - 1
                    self.assertEqual(image.mode, "RGB")
                    self.assertEqual(image.size, (12, 8))
                    self.assertEqual((tokens, seconds), (27, 9))
                    draft = (self.inputs / self.regions[index]["draft"]).read_text()
                    self.assertEqual(prompt, trial.PROMPT + draft)
                    return next(responses), {
                        "complete": True,
                        "finish": "eos",
                        "generated_tokens": 7,
                    }

                self.adapter.generate.side_effect = generate
                before = snapshot(self.inputs)
                transfer = trial.run(
                    self.manifest, self.output, model, tokens=27, seconds=9
                )
                revision = trial.PINNED_REVISIONS.get(model, "reviewed-test-sha")
                self.load.assert_called_once_with(model, revision)
                self.assertEqual(self.adapter.generate.call_count, 2)
                if model in trial.PINNED_REVISIONS:
                    self.api.model_info.assert_not_called()
                else:
                    self.api.model_info.assert_called_once_with(trial.MODELS[model][0])
                destination = self.output / model
                self.assertEqual(
                    (destination / "first.txt").read_bytes(),
                    b"  raw Caf\xc3\xa9 first\n\n",
                )
                self.assertEqual(
                    (destination / "second.txt").read_bytes(), b"second unchanged\n"
                )
                configuration = json.loads(
                    (destination / "configuration.json").read_text()
                )
                self.assertEqual(configuration["revision"], revision)
                self.assertEqual(configuration["tokens"], 27)
                summary = json.loads((destination / "summary.json").read_text())
                self.assertEqual(
                    [entry["id"] for entry in summary["regions"]], ["first", "second"]
                )
                for name in ("first", "second"):
                    entry = json.loads((destination / f"{name}.json").read_text())
                    self.assertEqual(entry["id"], name)
                    self.assertIs(entry["generation"]["complete"], True)
                    self.assertEqual(entry["torch_peak_allocated"], 4_000)
                    self.assertEqual(entry["after"]["reserved"], 3_000)
                self.assertEqual(transfer, self.output / f"{model}-results.zip")
                with ZipFile(transfer) as archive:
                    self.assertEqual(
                        set(archive.namelist()),
                        {
                            f"{model}/{name}"
                            for name in (
                                "configuration.json",
                                "summary.json",
                                "run.log",
                                "first.txt",
                                "first.json",
                                "second.txt",
                                "second.json",
                            )
                        },
                    )
                    for name in archive.namelist():
                        self.assertEqual(
                            archive.read(name), (self.output / name).read_bytes()
                        )
                self.assertEqual(snapshot(self.inputs), before)

    def test_incomplete_response_is_preserved_and_later_regions_are_not_run(self):
        raw = " \npartial Café answer without a terminator\n "
        self.adapter.generate.return_value = (
            raw,
            {"complete": False, "finish": "token_or_time_limit"},
        )
        with self.assertRaises(RuntimeError):
            trial.run(self.manifest, self.output, "qwen35_9b")
        self.load.assert_called_once()
        self.adapter.generate.assert_called_once()
        destination = self.output / "qwen35_9b"
        self.assertEqual((destination / "first.txt").read_bytes(), raw.encode())
        entry = json.loads((destination / "first.json").read_text())
        self.assertIs(entry["generation"]["complete"], False)
        self.assertFalse((destination / "second.txt").exists())
        self.assertFalse((destination / "summary.json").exists())
        with ZipFile(self.output / "qwen35_9b-results.zip") as archive:
            self.assertEqual(archive.read("qwen35_9b/first.txt"), raw.encode())
            self.assertIn("qwen35_9b/run.log", archive.namelist())
            self.assertNotIn("qwen35_9b/second.txt", archive.namelist())

    def test_unknown_completion_remains_explicit_review_evidence(self):
        self.adapter.generate.return_value = (
            "raw response",
            {"complete": None, "completion_requires_review": True},
        )
        trial.run(self.manifest, self.output, "minicpm45_int4")
        summary = json.loads((self.output / "minicpm45_int4/summary.json").read_text())
        for entry in summary["regions"]:
            self.assertIsNone(entry["generation"]["complete"])
            self.assertIs(entry["generation"]["completion_requires_review"], True)

    def test_cuda_and_non_t4_fail_before_revision_lookup_or_adapter_load(self):
        for available, device in ((False, "Tesla T4"), (True, "NVIDIA A100")):
            with self.subTest(available=available, device=device):
                self.torch.cuda.is_available.return_value = available
                self.torch.cuda.get_device_name.return_value = device
                output = self.root / f"rejected_{available}"
                with self.assertRaises(RuntimeError):
                    trial.run(self.manifest, output, "qwen35_9b")
                self.load.assert_not_called()
                self.api.model_info.assert_not_called()
                self.adapter.generate.assert_not_called()
                self.assertTrue((output / "qwen35_9b/run.log").is_file())
                self.assertTrue((output / "qwen35_9b-results.zip").is_file())

    def test_existing_results_and_transport_block_all_cuda_and_model_calls(self):
        for index, (name, symlink) in enumerate(
            (
                ("qwen35_9b", False),
                ("qwen35_9b-results.zip", False),
                ("qwen35_9b-results.zip", True),
            )
        ):
            with self.subTest(name=name, symlink=symlink):
                output = self.root / f"occupied_{index}"
                output.mkdir()
                target = output / name
                if symlink:
                    target.symlink_to(self.root / "absent-transport")
                elif name == "qwen35_9b":
                    target.mkdir()
                    (target / "first.txt").write_bytes(b"previous trial evidence")
                else:
                    target.write_bytes(b"previous transport")
                before = snapshot(self.root)
                with self.assertRaises(FileExistsError):
                    trial.run(self.manifest, output, "qwen35_9b")
                self.assertEqual(snapshot(self.root), before)
        self.torch.cuda.is_available.assert_not_called()
        self.load.assert_not_called()


class AdapterTests(unittest.TestCase):
    def setUp(self):
        self.torch = fake_torch()
        self.model = Mock()
        self.model.eval.return_value = self.model
        self.model.parameters.return_value = [
            SimpleNamespace(device=SimpleNamespace(type="cuda"))
        ]
        self.processor = Mock()
        self.model_type = Mock(from_pretrained=Mock(return_value=self.model))
        self.processor_type = Mock(from_pretrained=Mock(return_value=self.processor))
        self.quantization = Mock()
        self.tokenizer_type = Mock()
        self.enterContext(
            patch.dict(
                sys.modules,
                {
                    "torch": self.torch,
                    "transformers": module(
                        "transformers",
                        AutoModelForImageTextToText=self.model_type,
                        AutoProcessor=self.processor_type,
                        BitsAndBytesConfig=self.quantization,
                        AutoModel=self.model_type,
                        AutoTokenizer=self.tokenizer_type,
                    ),
                },
            )
        )

    def test_both_qwen_configs_are_explicit_nf4_float16_cuda_without_offload(self):
        for name, repo in (
            ("qwen35_9b", "Qwen/Qwen3.5-9B"),
            ("qwen3vl_8b", "Qwen/Qwen3-VL-8B-Instruct"),
        ):
            with self.subTest(name=name):
                self.model_type.from_pretrained.reset_mock()
                self.processor_type.from_pretrained.reset_mock()
                self.quantization.reset_mock()
                self.assertIsInstance(
                    trial.load_adapter(name, "chosen-sha"), trial.TransformersAdapter
                )
                self.quantization.assert_called_once_with(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=self.torch.float16,
                )
                self.model_type.from_pretrained.assert_called_once_with(
                    repo,
                    revision="chosen-sha",
                    dtype=self.torch.float16,
                    device_map={"": "cuda:0"},
                    quantization_config=self.quantization.return_value,
                    attn_implementation="sdpa",
                )
                self.assertEqual(
                    self.processor_type.from_pretrained.call_args.args, (repo,)
                )
                self.assertEqual(
                    self.processor_type.from_pretrained.call_args.kwargs["revision"],
                    "chosen-sha",
                )

    def test_minicpm_official_int4_revision_and_unknown_completion(self):
        repo = "openbmb/MiniCPM-V-4_5-int4"
        revision = "483d2c80286f066030298bf5ddc1d74325f9743d"
        self.assertEqual(trial.PINNED_REVISIONS["minicpm45_int4"], revision)
        adapter = trial.load_adapter("minicpm45_int4", revision)
        self.model_type.from_pretrained.assert_called_once_with(
            repo,
            revision=revision,
            trust_remote_code=True,
            device_map={"": "cuda:0"},
            torch_dtype=self.torch.float16,
        )
        self.quantization.assert_not_called()
        self.model.chat.return_value = " untouched MiniCPM response\n"
        with Image.new("RGB", (2, 3)) as image:
            response, metadata = adapter.generate(image, "draft prompt", 45, 12)
            self.model.chat.assert_called_once_with(
                image=None,
                msgs=[{"role": "user", "content": [image, "draft prompt"]}],
                tokenizer=self.tokenizer_type.from_pretrained.return_value,
                sampling=False,
                max_new_tokens=45,
                max_time=12,
                enable_thinking=False,
                max_slice_nums=9,
            )
        self.assertEqual(response, " untouched MiniCPM response\n")
        self.assertIsNone(metadata["complete"])
        self.assertIs(metadata["completion_requires_review"], True)

    def test_transformers_adapters_reject_any_cpu_parameter_without_fallback(self):
        self.model.parameters.return_value = [
            SimpleNamespace(device=SimpleNamespace(type="cuda")),
            SimpleNamespace(device=SimpleNamespace(type="cpu")),
        ]
        for name in ("qwen35_9b", "minicpm45_int4"):
            with self.subTest(name=name), self.assertRaises(RuntimeError):
                trial.load_adapter(name, "chosen-sha")

    def test_gemma_official_qat_gguf_projector_and_in_process_gpu_offload(self):
        repo = "google/gemma-4-12B-it-qat-q4_0-gguf"
        revision = "29d097773436b69ff9feafd636ab4cf873786537"
        self.assertEqual(trial.PINNED_REVISIONS["gemma4_12b"], revision)
        download = Mock(side_effect=["model.gguf", "projector.gguf"])
        gpu = Mock(return_value=True)
        llama = Mock(return_value=self.model)
        handler = Mock()
        with patch.dict(
            sys.modules,
            {
                "huggingface_hub": module("huggingface_hub", hf_hub_download=download),
                "llama_cpp": module(
                    "llama_cpp", Llama=llama, llama_supports_gpu_offload=gpu
                ),
                "llama_cpp.llama_chat_format": module(
                    "llama_cpp.llama_chat_format", Gemma4ChatHandler=handler
                ),
            },
        ):
            adapter = trial.load_adapter("gemma4_12b", revision)
            download.assert_has_calls(
                [
                    call(repo, "gemma-4-12b-it-qat-q4_0.gguf", revision=revision),
                    call(
                        repo, "mmproj-gemma-4-12b-it-qat-q4_0.gguf", revision=revision
                    ),
                ]
            )
            self.assertEqual(download.call_count, 2)
            handler.assert_called_once_with(
                clip_model_path="projector.gguf", use_gpu=True
            )
            llama.assert_called_once_with(
                model_path="model.gguf",
                chat_handler=handler.return_value,
                n_gpu_layers=-1,
                n_ctx=8192,
                n_batch=256,
                verbose=True,
            )
            self.model.create_chat_completion.return_value = {
                "choices": [
                    {
                        "message": {"content": "raw Gemma output\n"},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 45},
            }
            with Image.new("RGB", (2, 3)) as image:
                response, metadata = adapter.generate(image, "draft prompt", 45, 12)
            arguments = self.model.create_chat_completion.call_args.kwargs
            self.assertEqual(arguments["max_tokens"], 45)
            self.assertEqual(arguments["temperature"], 0.0)
            content = arguments["messages"][0]["content"]
            url = content[0]["image_url"]["url"]
            payload = io.BytesIO(base64.b64decode(url.split(",", 1)[1]))
            with Image.open(payload) as encoded:
                self.assertEqual(encoded.size, (2, 3))
                self.assertEqual(encoded.format, "PNG")
            self.assertEqual(content[1]["text"], "draft prompt")
            self.assertEqual(response, "raw Gemma output\n")
            self.assertIs(metadata["complete"], False)
            gpu.return_value = False
            download.reset_mock()
            llama.reset_mock()
            with self.assertRaises(RuntimeError):
                trial.load_adapter("gemma4_12b", revision)
            download.assert_not_called()
            llama.assert_not_called()


if __name__ == "__main__":
    unittest.main()
