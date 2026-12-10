# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import ast
from contextlib import contextmanager, nullcontext, redirect_stdout
import importlib.util
import json
import logging
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Optional, TypedDict, Unpack
import unittest
from unittest.mock import Mock, patch

from hcu_sglang.multimodal.glm5next_processor import (
    _get_processor,
    _load_encoder_processors,
    adapt_glm5next_image_processor,
)


PACKAGE = "hcu_sglang.multimodal.glm5next"
SOURCE = Path(__file__).resolve().parents[1] / "hcu_sglang/multimodal/glm5next"
DOCSTRING = "Base video processor test documentation."


class Component:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class ImageProcessor(Component):
    pass


class ImageProcessorFast(ImageProcessor):
    def _preprocess(self):
        pass


class VideoProcessor(Component):
    pass


class Tokenizer:
    def convert_tokens_to_ids(self, token):
        return {"<|image|>": 11, "<|video|>": 12}[token]


class ProcessorMixin:
    def __init__(self, *args, chat_template):
        self.chat_template = chat_template
        for name, argument in zip(self.attributes, args, strict=True):
            self.check_argument_for_proper_class(name, argument)
            setattr(self, name, argument)

    def check_argument_for_proper_class(self, name, argument):
        expected = {
            "image_processor": ImageProcessor,
            "tokenizer": Tokenizer,
            "video_processor": VideoProcessor,
        }[name]
        if not isinstance(argument, expected):
            raise TypeError(f"Invalid {name}")
        return expected


def add_start_docstrings(*parts):
    def decorate(cls):
        cls.__doc__ = "".join(parts) + (cls.__doc__ or "")
        return cls

    return decorate


def transformers_modules(docstring_present):
    video_utils = SimpleNamespace(BaseVideoProcessor=VideoProcessor)
    if docstring_present:
        video_utils.BASE_VIDEO_PROCESSOR_DOCSTRING = DOCSTRING
    return {
        "transformers": SimpleNamespace(video_processing_utils=video_utils),
        "transformers.video_processing_utils": video_utils,
        "transformers.processing_utils": SimpleNamespace(
            ImagesKwargs=TypedDict("ImagesKwargs", {}),
            VideosKwargs=TypedDict("VideosKwargs", {}),
            ProcessingKwargs=TypedDict("ProcessingKwargs", {}),
            ProcessorMixin=ProcessorMixin,
            MultiModalData=object,
            Unpack=Unpack,
        ),
        "transformers.image_utils": SimpleNamespace(
            OPENAI_CLIP_MEAN=(),
            OPENAI_CLIP_STD=(),
            ChannelDimension=object,
            ImageInput=object,
            PILImageResampling=SimpleNamespace(BICUBIC=3),
            SizeDict=dict,
            get_image_size=object,
        ),
        "transformers.utils": SimpleNamespace(
            logging=SimpleNamespace(get_logger=logging.getLogger),
            TensorType=object,
            add_start_docstrings=add_start_docstrings,
        ),
        "transformers.feature_extraction_utils": SimpleNamespace(BatchFeature=object),
        "transformers.image_processing_utils": SimpleNamespace(BatchFeature=object),
        "transformers.tokenization_utils_base": SimpleNamespace(
            PreTokenizedInput=list,
            PreTrainedTokenizerBase=SimpleNamespace(SPECIAL_TOKENS_ATTRIBUTES=["unk_token"]),
            TextInput=str,
        ),
        "transformers.video_utils": SimpleNamespace(
            VideoInput=object,
            VideoMetadata=object,
            group_videos_by_shape=object,
            reorder_videos=object,
        ),
        "numpy": SimpleNamespace(ndarray=object),
        "torch": SimpleNamespace(Tensor=object),
        "torchvision.transforms.v2": SimpleNamespace(functional=object()),
        PACKAGE + ".image_processing_glm5next": SimpleNamespace(
            Glm5nextImageProcessor=ImageProcessor,
            Glm5nextImageProcessorFast=ImageProcessorFast,
            ResizeMode=str,
            _get_pad_content_size=object,
            smart_resize=object,
        ),
    }


class Glm5nextProcessorCompatTests(unittest.TestCase):
    def check_legacy_processor(self, docstring_present):
        with patch.dict(sys.modules, transformers_modules(docstring_present)):
            for name in ("processing_glm5next", "video_processing_glm5next"):
                sys.modules.pop(f"{PACKAGE}.{name}", None)
            spec = importlib.util.spec_from_file_location(
                PACKAGE, SOURCE / "__init__.py"
            )
            package = importlib.util.module_from_spec(spec)
            sys.modules[PACKAGE] = package
            spec.loader.exec_module(package)

            self.assertEqual(
                DOCSTRING in package.Glm5nextVideoProcessor.__doc__, docstring_present
            )
            image = package.Glm5nextImageProcessorFast()
            tokenizer = Tokenizer()
            processor = package.Glm5nextProcessor(
                image, tokenizer, None, "template"
            )
            self.assertIsNone(processor.video_processor)
            self.assertIs(processor.image_processor, image)
            self.assertIs(processor.tokenizer, tokenizer)
            self.assertEqual(processor.chat_template, "template")
            self.assertEqual(
                (processor.image_token_id, processor.video_token_id), (11, 12)
            )

            video = package.Glm5nextVideoProcessor(min_image_tokens=1, max_image_tokens=16)
            self.assertIs(
                package.Glm5nextProcessor(image, tokenizer, video).video_processor,
                video,
            )
            with self.assertRaisesRegex(TypeError, "video_processor"):
                package.Glm5nextProcessor(image, tokenizer, object())
            with self.assertRaisesRegex(TypeError, "image_processor"):
                package.Glm5nextProcessor(None, tokenizer, None)
            with self.assertRaisesRegex(TypeError, "tokenizer"):
                package.Glm5nextProcessor(image, None, None)

    def test_5_12_1_video_docstring_export(self):
        self.check_legacy_processor(docstring_present=True)

    def test_5_19_0_without_video_docstring_export(self):
        self.check_legacy_processor(docstring_present=False)


@unittest.skipUnless(
    importlib.util.find_spec("transformers")
    and importlib.util.find_spec("torchvision"),
    "requires real Transformers and torchvision",
)
class Glm5nextInstalledTransformersTests(unittest.TestCase):
    media_settings = {
        "patch_size": 14,
        "merge_size": 2,
        "temporal_patch_size": 2,
        "patch_expand_factor": 1,
        "min_image_tokens": 4,
        "max_image_tokens": 16,
    }

    def checkpoint_location(self, folder, cached_repo):
        directory = Path(folder)
        load_kwargs = {"local_files_only": True}
        if not cached_repo:
            return directory, directory, load_kwargs
        revision = "a" * 40
        directory = (
            directory
            / "models--plugin-tests--glm5next"
            / "snapshots"
            / revision
            / "media"
        )
        directory.mkdir(parents=True)
        load_kwargs.update(cache_dir=folder, revision=revision, subfolder="media")
        return directory, "plugin-tests/glm5next", load_kwargs

    def build_processor(self, *, video=False):
        from tokenizers import Tokenizer as BackendTokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        from hcu_sglang.multimodal.glm5next import (
            Glm5nextImageProcessorFast,
            Glm5nextProcessor,
            Glm5nextVideoProcessor,
        )

        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=BackendTokenizer(
                WordLevel(
                    {"[UNK]": 0, "<|image|>": 1, "<|video|>": 2, "hello": 3},
                    unk_token="[UNK]",
                )
            ),
            unk_token="[UNK]",
        )
        image_processor = Glm5nextImageProcessorFast(**self.media_settings)
        video_processor = (
            Glm5nextVideoProcessor(
                **self.media_settings, fps_interval=2, max_frame_count_dynamic=2048
            )
            if video
            else None
        )
        return Glm5nextProcessor(
            image_processor, tokenizer, video_processor, "{{ messages[0].content }}"
        )

    def test_image_only_save_and_reload(self):
        import torch

        processor = self.build_processor()
        with TemporaryDirectory() as folder:
            saved = processor.save_pretrained(folder)
            config_path = Path(folder) / "processor_config.json"
            self.assertIn(str(config_path), saved)
            self.assertTrue((Path(folder) / "tokenizer.json").is_file())
            self.assertTrue((Path(folder) / "chat_template.jinja").is_file())
            self.assertNotIn("video_processor", json.loads(config_path.read_text()))
            restored = type(processor).from_pretrained(folder, local_files_only=True)
        self.assertIsNone(processor.video_processor)
        self.assertIsNone(restored.video_processor)
        self.assertEqual(restored.to_dict(), processor.to_dict())
        self.assertIn("pixel_values", restored.model_input_names)
        self.assertEqual(restored.chat_template, processor.chat_template)
        self.assertEqual(restored(text="hello")["input_ids"], [[3]])
        image = torch.zeros((3, 56, 56), dtype=torch.uint8)
        image_options = {
            "return_tensors": "pt",
            "images_kwargs": {"do_normalize": False},
        }
        original_pixels = processor(text="hello", images=image, **image_options)[
            "pixel_values"
        ]
        restored_pixels = restored(text="hello", images=image, **image_options)[
            "pixel_values"
        ]
        self.assertTrue(torch.equal(restored_pixels, original_pixels))
        self.assertEqual(
            restored.apply_chat_template(
                [{"role": "user", "content": "hello"}], tokenize=False
            ),
            "hello",
        )
        with self.assertRaisesRegex(ValueError, "video_processor"):
            restored(text="hello", videos=object())

    def test_configured_video_is_saved_and_types_are_checked(self):
        import torch

        processor = self.build_processor(video=True)
        with TemporaryDirectory() as folder:
            processor.save_pretrained(folder)
            saved = json.loads((Path(folder) / "processor_config.json").read_text())
            self.assertEqual(
                saved["video_processor"], processor.video_processor.to_dict()
            )
            restored = type(processor).from_pretrained(folder, local_files_only=True)
        self.assertEqual(restored.to_dict(), processor.to_dict())
        frames = torch.zeros((2, 3, 31, 37), dtype=torch.uint8)
        output = restored(
            text="hello",
            videos=frames,
            return_tensors="pt",
            videos_kwargs={"do_normalize": False, "do_sample_frames": False},
        )
        self.assertEqual(output["video_grid_thw"].tolist(), [[1, 4, 4]])
        with self.assertRaisesRegex(TypeError, "video_processor"):
            type(processor)(processor.image_processor, processor.tokenizer, object())

    def test_reload_applies_media_and_tokenizer_overrides(self):
        from transformers.image_utils import PILImageResampling

        for video in (False, True):
            with self.subTest(video=video), TemporaryDirectory() as folder:
                processor = self.build_processor(video=video)
                processor.save_pretrained(folder)
                restored = type(processor).from_pretrained(
                    folder,
                    local_files_only=True,
                    do_resize=False,
                    resample=PILImageResampling.NEAREST,
                    fps=8,
                    size={"height": 56, "width": 56},
                    patch_expand_factor=2,
                    padding_side="left",
                )
                self.assertFalse(restored.image_processor.do_resize)
                self.assertEqual(
                    restored.image_processor.resample, PILImageResampling.NEAREST
                )
                self.assertEqual(restored.image_processor.patch_expand_factor, 2)
                self.assertNotIn("fps", restored.image_processor.to_dict())
                self.assertEqual(restored.tokenizer.padding_side, "left")
                saved = Path(folder) / "reexport"
                restored.save_pretrained(saved)
                saved_options = json.loads((saved / "tokenizer_config.json").read_text())
                for name in ("do_resize", "resample", "fps", "size", "patch_expand_factor"):
                    self.assertNotIn(name, restored.tokenizer.init_kwargs)
                    self.assertNotIn(name, saved_options)
                if video:
                    self.assertFalse(restored.video_processor.do_resize)
                    self.assertEqual(
                        restored.video_processor.resample, PILImageResampling.NEAREST
                    )
                    self.assertEqual(restored.video_processor.patch_expand_factor, 2)
                    self.assertEqual(restored.video_processor.fps, 8)
                else:
                    self.assertIsNone(restored.video_processor)

    def test_registered_auto_processor_round_trips_exported_code(self):
        from transformers import AutoProcessor
        from transformers.image_utils import PILImageResampling

        for video in (False, True):
            with (
                self.subTest(video=video),
                TemporaryDirectory(prefix="glm5next_export_") as folder,
            ):
                processor = self.build_processor(video=video)
                cls = type(processor)
                with patch.object(cls, "_auto_class", None):
                    cls.register_for_auto_class()
                    processor.save_pretrained(folder)
                for module in ("processing", "image_processing", "video_processing", "config_loading"):
                    self.assertTrue((Path(folder) / f"{module}_glm5next.py").is_file())
                restored = AutoProcessor.from_pretrained(
                    folder,
                    trust_remote_code=True,
                    local_files_only=True,
                    do_resize=False,
                    resample=PILImageResampling.NEAREST,
                    fps=8,
                )
                self.assertTrue(
                    type(restored).__module__.startswith("transformers_modules.")
                )
                self.assertEqual(restored.chat_template, processor.chat_template)
                self.assertEqual(restored(text="hello")["input_ids"], [[3]])
                self.assertFalse(restored.image_processor.do_resize)
                self.assertEqual(
                    restored.image_processor.resample, PILImageResampling.NEAREST
                )
                if video:
                    self.assertFalse(restored.video_processor.do_resize)
                    self.assertEqual(
                        restored.video_processor.resample, PILImageResampling.NEAREST
                    )
                    self.assertEqual(restored.video_processor.fps, 8)
                else:
                    self.assertIsNone(restored.video_processor)

    def test_builtin_and_bundled_components_reload_independently(self):
        from transformers import CLIPImageProcessor, Qwen2VLVideoProcessor
        from transformers.image_utils import PILImageResampling

        combinations = (
            (CLIPImageProcessor, None),
            (CLIPImageProcessor, "bundled"),
            (None, Qwen2VLVideoProcessor),
            (CLIPImageProcessor, Qwen2VLVideoProcessor),
        )
        for image_class, video_class in combinations:
            with (
                self.subTest(image_class=image_class, video_class=video_class),
                TemporaryDirectory() as folder,
            ):
                processor = self.build_processor(video=video_class == "bundled")
                if image_class is not None:
                    processor.image_processor = image_class()
                if video_class not in (None, "bundled"):
                    processor.video_processor = video_class()
                processor.save_pretrained(folder)
                restored = type(processor).from_pretrained(
                    folder,
                    local_files_only=True,
                    do_resize=False,
                    resample=PILImageResampling.NEAREST,
                    fps=8,
                    patch_expand_factor=2,
                    fps_interval=4,
                )
                self.assertIs(
                    type(restored.image_processor), type(processor.image_processor)
                )
                self.assertFalse(restored.image_processor.do_resize)
                self.assertEqual(
                    restored.image_processor.resample, PILImageResampling.NEAREST
                )
                if image_class is None:
                    self.assertEqual(restored.image_processor.patch_expand_factor, 2)
                else:
                    self.assertNotIn(
                        "patch_expand_factor", restored.image_processor.to_dict()
                    )
                if processor.video_processor is None:
                    self.assertIsNone(restored.video_processor)
                else:
                    self.assertIs(
                        type(restored.video_processor), type(processor.video_processor)
                    )
                    self.assertFalse(restored.video_processor.do_resize)
                    self.assertEqual(
                        restored.video_processor.resample, PILImageResampling.NEAREST
                    )
                    self.assertEqual(restored.video_processor.fps, 8)
                    if video_class == "bundled":
                        self.assertEqual(restored.video_processor.fps_interval, 4)
                    else:
                        self.assertNotIn(
                            "fps_interval", restored.video_processor.to_dict()
                        )

    def test_fast_image_processor_direct_resize_uses_resample(self):
        import torch
        from torchvision.transforms.v2 import functional as F
        from transformers.image_utils import PILImageResampling

        from hcu_sglang.multimodal.glm5next import Glm5nextImageProcessorFast

        image = (torch.arange(3 * 31 * 37) % 251).to(torch.uint8).view(3, 31, 37)
        for mode, content_size in (("resize", (56, 56)), ("pad", (46, 56))):
            with self.subTest(mode=mode):
                processor = Glm5nextImageProcessorFast(
                    **self.media_settings,
                    resize_mode=mode,
                    resample=PILImageResampling.BICUBIC,
                    do_normalize=False,
                )
                pixels = processor(image, return_tensors="pt")["pixel_values"]
                resized = F.resize(image, content_size, F.InterpolationMode.BICUBIC)
                if mode == "pad":
                    resized = F.pad(resized, [0, 0, 0, 10])
                reference = processor(resized, do_resize=False, return_tensors="pt")[
                    "pixel_values"
                ]
                self.assertEqual(pixels.numel(), 18816)
                self.assertTrue(torch.equal(pixels, reference))

    def test_legacy_separate_media_files_keep_optional_video(self):
        from transformers import CLIPImageProcessor, Qwen2VLVideoProcessor

        for video in (False, True):
            with self.subTest(video=video), TemporaryDirectory() as folder:
                processor = self.build_processor()
                processor.tokenizer.save_pretrained(folder)
                CLIPImageProcessor().save_pretrained(folder)
                if video:
                    Qwen2VLVideoProcessor().save_pretrained(folder)
                restored = type(processor).from_pretrained(
                    folder, local_files_only=True, do_resize=False, fps=8
                )
                self.assertIsInstance(restored.image_processor, CLIPImageProcessor)
                self.assertFalse(restored.image_processor.do_resize)
                if video:
                    self.assertIsInstance(
                        restored.video_processor, Qwen2VLVideoProcessor
                    )
                    self.assertEqual(restored.video_processor.fps, 8)
                else:
                    self.assertIsNone(restored.video_processor)

    def test_legacy_video_is_detected_independently_from_image_layout(self):
        from transformers import (
            CLIPImageProcessor,
            PreTrainedConfig,
            Qwen2VLImageProcessor,
            Qwen2VLVideoProcessor,
        )

        for layout in ("nested_image", "shared_file"):
            for cached_repo in (False, True):
                with (
                    self.subTest(layout=layout, cached_repo=cached_repo),
                    TemporaryDirectory() as folder,
                ):
                    directory, model_id, load_kwargs = self.checkpoint_location(folder, cached_repo)
                    if cached_repo:
                        PreTrainedConfig().save_pretrained(directory)

                    processor = self.build_processor()
                    if layout == "nested_image":
                        processor.image_processor = CLIPImageProcessor()
                        processor.save_pretrained(directory)
                    else:
                        processor.tokenizer.save_pretrained(directory)
                        Qwen2VLImageProcessor().save_pretrained(directory)

                    image_only = type(processor).from_pretrained(model_id, **load_kwargs)
                    self.assertIsNone(image_only.video_processor)

                    video = Qwen2VLVideoProcessor()
                    if layout == "nested_image":
                        video.save_pretrained(directory)
                    else:
                        shared = directory / "preprocessor_config.json"
                        config = json.loads(shared.read_text())
                        config.update(video.to_dict())
                        shared.write_text(json.dumps(config))

                    restored = type(processor).from_pretrained(
                        model_id, fps=8, **load_kwargs
                    )
                    self.assertIsInstance(restored.video_processor, Qwen2VLVideoProcessor)
                    self.assertEqual(restored.video_processor.fps, 8)
                    self.assertNotIn("fps", restored.tokenizer.init_kwargs)
                    if layout == "nested_image":
                        self.assertIsInstance(restored.image_processor, CLIPImageProcessor)
                    else:
                        self.assertIsInstance(restored.image_processor, Qwen2VLImageProcessor)
                        self.assertNotEqual(getattr(restored.image_processor, "fps", None), 8)

    def test_standalone_image_override_applies_component_patch_size(self):
        import torch
        from transformers import Qwen2VLImageProcessor

        image = torch.zeros((3, 56, 56), dtype=torch.uint8)
        for use_minimal_config in (False, True):
            with (
                self.subTest(use_minimal_config=use_minimal_config),
                TemporaryDirectory() as folder,
            ):
                processor = self.build_processor()
                processor.tokenizer.save_pretrained(folder)
                Qwen2VLImageProcessor().save_pretrained(folder)
                if use_minimal_config:
                    (Path(folder) / "preprocessor_config.json").write_text(
                        json.dumps({"image_processor_type": "Qwen2VLImageProcessor"})
                    )

                restored = type(processor).from_pretrained(
                    folder,
                    local_files_only=True,
                    do_resize=False,
                    patch_size=28,
                    padding_side="left",
                )
                output = restored(text="hello", images=image, return_tensors="pt")
                self.assertEqual(output["image_grid_thw"].tolist(), [[1, 2, 2]])
                self.assertEqual(output["pixel_values"].shape, (4, 4704))
                self.assertFalse(restored.image_processor.do_resize)
                self.assertEqual(restored.image_processor.patch_size, 28)
                self.assertEqual(restored.tokenizer.padding_side, "left")
                self.assertNotIn("patch_size", restored.tokenizer.init_kwargs)
                self.assertIsNone(restored.video_processor)

    def test_bundled_media_accept_required_overrides_on_first_construction(self):
        from hcu_sglang.multimodal.glm5next import (
            Glm5nextImageProcessorFast,
            Glm5nextVideoProcessor,
        )

        for modality, component_class in (
            ("image", Glm5nextImageProcessorFast),
            ("video", Glm5nextVideoProcessor),
        ):
            with self.subTest(modality=modality), TemporaryDirectory() as folder:
                processor = self.build_processor(video=modality == "video")
                processor.save_pretrained(folder)
                config_path = Path(folder) / "processor_config.json"
                config = json.loads(config_path.read_text())
                config[f"{modality}_processor"] = {
                    f"{modality}_processor_type": component_class.__name__,
                }
                config_path.write_text(json.dumps(config))
                media_kwargs = self.media_settings | {
                    "min_image_tokens": 5,
                    "max_image_tokens": 20,
                }
                restored = type(processor).from_pretrained(
                    folder, local_files_only=True, padding_side="left", **media_kwargs
                )
                component = getattr(restored, f"{modality}_processor")
                self.assertIs(type(component), component_class)
                self.assertEqual(
                    (component.min_image_tokens, component.max_image_tokens), (5, 20)
                )
                self.assertEqual(restored.tokenizer.padding_side, "left")
                self.assertFalse(
                    media_kwargs.keys() & restored.tokenizer.init_kwargs.keys()
                )

    def test_checkpoint_image_auto_map_wins_over_bundled_name(self):
        import torch

        with TemporaryDirectory(prefix="glm5next_auto_map_") as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.tokenizer.save_pretrained(directory)
            (directory / "checkpoint_image.py").write_text(
                """from transformers import CLIPImageProcessor
from transformers.processing_utils import ImagesKwargs

class CheckpointKwargs(ImagesKwargs, total=False):
    checkpoint_value: int
    padding_side: str
    model_max_length: int

class Glm5nextImageProcessorFast(CLIPImageProcessor):
    valid_kwargs = CheckpointKwargs
    checkpoint_value = None
    padding_side = None
    model_max_length = None

    @classmethod
    def from_pretrained(cls, path, checkpoint_resolution=None, **kwargs):
        result = super().from_pretrained(path, **kwargs)
        processor = result[0] if isinstance(result, tuple) else result
        processor.runtime_resolution = checkpoint_resolution
        return result

    @classmethod
    def from_dict(cls, config, checkpoint_scale=None, **kwargs):
        result = super().from_dict(config, **kwargs)
        processor = result[0] if isinstance(result, tuple) else result
        processor.runtime_scale = checkpoint_scale
        return result

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.checkpoint_value is not None

    def _preprocess(self, images, interpolation=None, **kwargs):
        self.received_interpolation = interpolation
        return super()._preprocess(images, **kwargs)

    def preprocess(self, images, **kwargs):
        result = super().preprocess(images, **kwargs)
        result['pixel_values'] = result['pixel_values'] + self.checkpoint_value
        return result
"""
            )
            config = self.media_settings | {
                "image_processor_type": "Glm5nextImageProcessorFast",
                "auto_map": {
                    "AutoImageProcessor": "checkpoint_image.Glm5nextImageProcessorFast"
                },
            }
            (directory / "preprocessor_config.json").write_text(json.dumps(config))
            restored = type(processor).from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=True,
                checkpoint_value=7,
                checkpoint_resolution=32,
                checkpoint_scale=2,
                padding_side="left",
                model_max_length=1234,
                unknown_text_mode="custom",
                unknown_text_limit=9,
            )
            image = restored.image_processor
            self.assertTrue(type(image).__module__.startswith("transformers_modules."))
            self.assertTrue(type(image).__module__.endswith(".checkpoint_image"))
            adapt_glm5next_image_processor(restored)
            pixels = image(
                torch.zeros((3, 56, 56), dtype=torch.uint8),
                return_tensors="pt",
                do_center_crop=False,
                do_resize=False,
                do_normalize=False,
                do_rescale=False,
            )["pixel_values"]
            self.assertEqual(pixels.shape, (1, 3, 56, 56))
            self.assertTrue(torch.all(pixels == 7).item())
            self.assertIsNotNone(image.received_interpolation)
            self.assertEqual((image.runtime_resolution, image.runtime_scale), (32, 2))
            self.assertEqual(restored.tokenizer.padding_side, "left")
            self.assertEqual(restored.tokenizer.model_max_length, 1234)
            self.assertEqual(
                (image.padding_side, image.model_max_length), ("left", 1234)
            )
            self.assertEqual(
                restored.tokenizer.init_kwargs["unknown_text_mode"], "custom"
            )
            self.assertEqual(restored.tokenizer.init_kwargs["unknown_text_limit"], 9)
            self.assertFalse(
                {"checkpoint_resolution", "checkpoint_scale"} & image.to_dict().keys()
            )
            for key in (
                "checkpoint_value",
                "checkpoint_resolution",
                "checkpoint_scale",
            ):
                self.assertNotIn(key, restored.tokenizer.init_kwargs)
            with self.assertRaises(ValueError):
                type(processor).from_pretrained(
                    directory, local_files_only=True, trust_remote_code=False
                )

    @contextmanager
    def host_loaders(
        self,
        model_folder,
        media_folder,
        *,
        load_model_config=None,
        mock_audio=True,
        load_tokenizer_impl=None,
        download_impl=None,
    ):
        from transformers import AutoProcessor, AutoTokenizer

        def resolve_file(model_path, filename, revision):
            return Path(model_path) / filename

        def load_tokenizer(
            path,
            *args,
            tokenizer_revision,
            tokenizer_mode,
            tokenizer_backend,
            **kwargs,
        ):
            return AutoTokenizer.from_pretrained(
                path, *args, tokenizer_revision=tokenizer_revision, **kwargs
            )

        get_tokenizer = Mock(side_effect=load_tokenizer_impl or load_tokenizer)
        normalize_backend = Mock(return_value="pil")
        stub_model = SimpleNamespace(
            model_path=model_folder, revision=None, trust_remote_code=False
        )
        modules = {
            "sglang.srt.utils.hf_transformers.common": SimpleNamespace(
                AutoConfig=SimpleNamespace(
                    from_pretrained=Mock(
                        side_effect=load_model_config,
                        return_value=SimpleNamespace(model_type="glm5_next"),
                    )
                ),
                download_from_hf=Mock(
                    side_effect=download_impl, return_value=media_folder
                ),
                resolve_runai_obj_uri=lambda path: path,
                _resolve_local_or_cached_file=resolve_file,
                _cached_file_exists=lambda path, name, revision: resolve_file(
                    path, name, revision
                ).is_file(),
            ),
            "sglang.srt.utils.hf_transformers.processor": SimpleNamespace(
                _normalize_image_processor_backend=normalize_backend,
            ),
            "sglang.srt.utils.hf_transformers.tokenizer": SimpleNamespace(
                get_tokenizer=get_tokenizer,
                _fix_added_tokens_encoding=Mock(),
            ),
            "sglang.srt.runtime_context": SimpleNamespace(
                get_mm=lambda: SimpleNamespace(),
                get_model=lambda: stub_model,
                get_serving=lambda: SimpleNamespace(tokenizer_path=media_folder),
            ),
            "sglang.srt.utils.hf_transformers_utils": SimpleNamespace(
                resolve_image_processor_backend=Mock(return_value="pil"),
            ),
        }
        fallback = Mock(
            side_effect=AssertionError("legacy checkpoint delegated to host")
        )
        audio = (
            patch.object(
                AutoProcessor, "from_pretrained", return_value=SimpleNamespace()
            )
            if mock_audio
            else nullcontext()
        )
        with patch.dict(sys.modules, modules), audio as load_audio:
            yield fallback, get_tokenizer, normalize_backend, load_audio

    def load_locked_host_functions(self, filename, names, scope):
        if source_root := os.getenv("SGLANG_SOURCE_ROOT"):
            package = Path(source_root) / "sglang"
        elif (spec := importlib.util.find_spec("sglang")) is not None and spec.origin:
            package = Path(spec.origin).resolve().parent
        else:
            self.skipTest("requires the host sglang source (SGLANG_SOURCE_ROOT)")
        source = package / "srt/utils/hf_transformers" / filename
        nodes = [
            node
            for node in ast.parse(source.read_text()).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        self.assertEqual({node.name for node in nodes}, names)
        exec(
            compile(ast.Module(body=nodes, type_ignores=[]), str(source), "exec"), scope
        )

    def locked_host_get_processor(self):
        from transformers import (
            AutoConfig,
            AutoProcessor,
            AutoTokenizer,
            PreTrainedTokenizerBase,
        )

        scope = {
            "Optional": Optional,
            "AutoConfig": AutoConfig,
            "AutoProcessor": AutoProcessor,
            "AutoTokenizer": AutoTokenizer,
            "PreTrainedTokenizerBase": PreTrainedTokenizerBase,
            "logger": logging.getLogger(__name__),
            "_IMAGE_PROCESSOR_BACKENDS": {"auto", "torchvision", "pil"},
            "_CUSTOMIZED_MM_PROCESSOR": {},
            "_TOKENIZERS_BACKEND": "TokenizersBackend",
            "resolve_runai_obj_uri": lambda path: path,
            "get_tokenizer_from_processor": lambda processor: processor.tokenizer,
            "get_tokenizer": Mock(
                side_effect=AssertionError("unexpected host tokenizer reload")
            ),
            "download_from_hf": Mock(
                side_effect=AssertionError("unexpected host download")
            ),
        }
        for name in (
            "is_mistral_model",
            "_is_deepseek_ocr2_model",
            "_is_deepseek_ocr_model",
        ):
            scope[name] = lambda _: False
        for name in (
            "_install_tokenizer_warnings_filter",
            "patch_mistral_common_tokenizer",
            "_fix_special_tokens_pattern",
            "_fix_added_tokens_encoding",
            "attach_additional_stop_token_ids",
        ):
            scope[name] = lambda _: None
        self.load_locked_host_functions(
            "processor.py",
            {
                "get_processor",
                "_normalize_image_processor_backend",
                "_apply_image_processor_backend",
            },
            scope,
        )
        return scope["get_processor"]

    def locked_host_get_tokenizer(self):
        from transformers import (
            AutoTokenizer,
            PreTrainedTokenizer,
            PreTrainedTokenizerFast,
        )
        from typing import Union

        scope = {
            "Optional": Optional,
            "Union": Union,
            "AutoTokenizer": AutoTokenizer,
            "PreTrainedTokenizer": PreTrainedTokenizer,
            "PreTrainedTokenizerFast": PreTrainedTokenizerFast,
            "_FAST_LLAMA_TOKENIZER": "LlamaTokenizerFast",
            "_TOKENIZERS_BACKEND": "TokenizersBackend",
            "check_gguf_file": lambda _: False,
            "_resolve_tokenizer_name": lambda path, _: path,
            "is_bare_tekken_checkpoint": lambda *_: False,
            "_resolve_tokenizers_backend": Mock(
                side_effect=AssertionError("unexpected tokenizer retry")
            ),
            "_apply_post_load_fixes": lambda tokenizer, *_: tokenizer,
        }
        self.load_locked_host_functions(
            "tokenizer.py", {"get_tokenizer", "_auto_tokenizer_from_pretrained"}, scope
        )
        return scope["get_tokenizer"]

    def test_component_scopes_route_private_options_without_unused_report(self):
        from transformers import CLIPImageProcessor

        with TemporaryDirectory(prefix="glm5next_scoped_") as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.image_processor = CLIPImageProcessor()
            processor.save_pretrained(directory)
            (directory / "video_preprocessor_config.json").write_text(
                json.dumps(
                    {
                        "video_processor_type": "CheckpointVideo",
                        "auto_map": {
                            "AutoVideoProcessor": "checkpoint_video.CheckpointVideo"
                        },
                    }
                )
            )
            (
                directory / "checkpoint_video.py"
            ).write_text("""from transformers import Qwen2VLVideoProcessor

class CheckpointVideo(Qwen2VLVideoProcessor):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        frames = kwargs.pop("checkpoint_frames")
        block = kwargs.pop("checkpoint_block")
        assert "image_only" not in kwargs
        assert "text_only" not in kwargs
        assert "tokenizer_kwargs" not in kwargs
        kwargs.pop("return_unused_kwargs", None)
        processor = super().from_pretrained(path, **kwargs)
        processor.runtime_shape = frames, block
        return processor
""")
            restored = type(processor).from_pretrained(
                directory,
                trust_remote_code=True,
                local_files_only=True,
                image_processor_kwargs={"do_resize": False, "image_only": "image"},
                video_processor_kwargs={
                    "checkpoint_frames": 48,
                    "checkpoint_block": 16,
                },
                tokenizer_kwargs={"text_only": 42, "padding_side": "left"},
                unknown_flat_text=True,
            )
            self.assertEqual(restored.video_processor.runtime_shape, (48, 16))
            self.assertFalse(restored.image_processor.do_resize)
            self.assertTrue(restored.video_processor.do_resize)
            self.assertEqual(restored.tokenizer.padding_side, "left")
            self.assertEqual(restored.tokenizer.init_kwargs["text_only"], 42)
            self.assertIs(restored.tokenizer.init_kwargs["unknown_flat_text"], True)
            scoped_names = {
                "image_processor_kwargs",
                "video_processor_kwargs",
                "tokenizer_kwargs",
            }
            video_keys = {"checkpoint_frames", "checkpoint_block"}
            self.assertFalse(
                (scoped_names | video_keys | {"text_only"})
                & restored.image_processor.to_dict().keys()
            )
            self.assertFalse(
                (scoped_names | {"text_only", "image_only"})
                & restored.video_processor.to_dict().keys()
            )
            self.assertFalse(
                (scoped_names | video_keys | {"image_only"})
                & restored.tokenizer.init_kwargs.keys()
            )
            for name in sorted(scoped_names):
                with self.subTest(name=name), self.assertRaisesRegex(TypeError, name):
                    type(processor).from_pretrained(
                        directory, local_files_only=True, **{name: []}
                    )

    def test_service_and_encoder_load_the_same_legacy_media(self):
        from transformers import Qwen2VLVideoProcessor

        from hcu_sglang.multimodal.glm5next import Glm5nextImageProcessorFast

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.save_pretrained(directory)
            (directory / "processor_config.json").write_text(
                json.dumps(
                    {
                        "processor_class": "Glm5NextProcessor",
                        "image_processor": self.media_settings
                        | {"image_processor_type": "Glm5NextImageProcessor"},
                    }
                )
            )
            Qwen2VLVideoProcessor(fps=8).save_pretrained(directory)

            encoder = SimpleNamespace(model_type="glm5_next")
            with self.host_loaders(folder, folder) as (
                fallback,
                get_tokenizer,
                normalize_backend,
                load_audio,
            ):
                service = _get_processor(
                    fallback,
                    folder,
                    use_fast=False,
                    fps=8,
                    padding_side="left",
                    local_files_only=True,
                )
                self.assertIsInstance(service.video_processor, Qwen2VLVideoProcessor)
                self.assertEqual(service.video_processor.fps, 8)
                override = _get_processor(
                    fallback, folder, fps=9, local_files_only=True
                )
                self.assertEqual(override.video_processor.fps, 9)
                _load_encoder_processors(fallback, encoder, object())
            fallback.assert_not_called()
            self.assertEqual(get_tokenizer.call_count, 2)
            for call in get_tokenizer.call_args_list:
                self.assertNotIn("fps", call.kwargs)
                self.assertNotIn("backend", call.kwargs)
            self.assertNotIn("fps", load_audio.call_args.kwargs)
            self.assertEqual(service.tokenizer.padding_side, "left")
            normalize_backend.assert_any_call(None, False)
            for loaded in (service, encoder):
                self.assertIsInstance(
                    loaded.image_processor, Glm5nextImageProcessorFast
                )
                self.assertIsInstance(loaded.video_processor, Qwen2VLVideoProcessor)
                self.assertEqual(loaded.video_processor.fps, 8)
            self.assertIsNone(encoder.audio_processor)

    def test_split_glm_hooks_default_untyped_nested_media(self):
        from hcu_sglang.multimodal.glm5next import (
            Glm5nextImageProcessorFast,
            Glm5nextVideoProcessor,
        )

        with TemporaryDirectory() as model_folder, TemporaryDirectory() as media_folder:
            (Path(model_folder) / "config.json").write_text(
                '{"model_type": "glm5_next"}'
            )
            processor = self.build_processor(video=True)
            processor.save_pretrained(media_folder)
            config_path = Path(media_folder) / "processor_config.json"
            config = json.loads(config_path.read_text())
            video_config = config["video_processor"]
            for key in (
                "video_processor_type",
                "fps_interval",
                "max_frame_count_dynamic",
            ):
                video_config.pop(key)
            video_config["fps"] = 8
            for untyped_image in (False, True):
                with self.subTest(untyped_image=untyped_image):
                    if untyped_image:
                        config["image_processor"].pop("image_processor_type")
                    config_path.write_text(json.dumps(config))
                    encoder = SimpleNamespace(model_type="glm5_next")
                    with self.host_loaders(model_folder, media_folder) as (
                        fallback,
                        *_,
                    ):
                        server = _get_processor(
                            fallback,
                            media_folder,
                            model_name=model_folder,
                            local_files_only=True,
                        )
                        _load_encoder_processors(fallback, encoder, object())
                    fallback.assert_not_called()
                    for loaded in (server, encoder):
                        self.assertIs(
                            type(loaded.image_processor), Glm5nextImageProcessorFast
                        )
                        self.assertIs(
                            type(loaded.video_processor), Glm5nextVideoProcessor
                        )
                        self.assertEqual(
                            (
                                loaded.video_processor.fps,
                                loaded.video_processor.fps_interval,
                                loaded.video_processor.max_frame_count_dynamic,
                            ),
                            (8, 8, 2048),
                        )

    def test_hooks_reject_invalid_top_level_processor_config(self):
        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.tokenizer.save_pretrained(directory)
            (directory / "preprocessor_config.json").write_text(
                json.dumps(
                    self.media_settings
                    | {
                        "processor_class": "Glm5nextProcessor",
                        "image_processor_type": "Glm5nextImageProcessorFast",
                    }
                )
            )
            config_path = directory / "processor_config.json"
            encoder = SimpleNamespace(model_type="glm5_next")
            with self.host_loaders(folder, folder) as (fallback, get_tokenizer, *_):
                hooks = {
                    "service": lambda: _get_processor(
                        fallback, folder, local_files_only=True
                    ),
                    "encoder": lambda: _load_encoder_processors(
                        fallback, encoder, object()
                    ),
                    "direct": lambda: type(processor).from_pretrained(
                        directory, local_files_only=True
                    ),
                }
                for invalid in ("null", "[]", '"invalid"', "{"):
                    config_path.write_text(invalid)
                    for hook_name, run_hook in hooks.items():
                        with self.subTest(invalid=invalid, hook=hook_name):
                            with self.assertRaisesRegex(
                                ValueError, r"processor_config\.json"
                            ):
                                run_hook()
                fallback.assert_not_called()
                get_tokenizer.assert_not_called()
                config_path.unlink()
                self.assertIsNotNone(hooks["service"]().image_processor)
                hooks["encoder"]()
                self.assertIsNotNone(encoder.image_processor)
                self.assertIsNotNone(hooks["direct"]().image_processor)

    def test_service_model_config_uses_checkpoint_location(self):
        from transformers import AutoConfig, PreTrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        class LegacyGlmConfig(PreTrainedConfig):
            model_type = "glm5_next"

        for layout in ("same", "split_media", "split_model"):
            with (
                self.subTest(layout=layout),
                TemporaryDirectory() as folder,
                patch.dict(
                    CONFIG_MAPPING._extra_content, {"glm5_next": LegacyGlmConfig}
                ),
            ):
                directory = Path(folder)
                tokenizer_path = directory / "tokens"
                media = tokenizer_path / "media"
                media.mkdir(parents=True)
                model_path = tokenizer_path if layout == "same" else directory / "model"
                model_path.mkdir(exist_ok=True)
                model_config_dir = media if layout == "same" else model_path
                (model_config_dir / "config.json").write_text(
                    '{"model_type": "glm5_next"}'
                )
                processor_dir = model_path if layout == "split_model" else media
                processor = self.build_processor()
                processor.save_pretrained(processor_dir)
                processor.tokenizer.save_pretrained(media)

                def load_model_config(path, **kwargs):
                    config = AutoConfig.from_pretrained(path, **kwargs)
                    self.assertIsInstance(config, LegacyGlmConfig)
                    self.assertEqual(
                        kwargs.get("subfolder"), "media" if layout == "same" else None
                    )
                    self.assertEqual(kwargs["revision"], "test-revision")
                    self.assertTrue(kwargs["local_files_only"])
                    self.assertIs(kwargs["token"], False)
                    return config

                with self.host_loaders(
                    str(model_path),
                    str(tokenizer_path),
                    load_model_config=load_model_config,
                ) as (
                    fallback,
                    get_tokenizer,
                    *_,
                ):
                    restored = _get_processor(
                        fallback,
                        str(tokenizer_path),
                        model_name=None if layout == "same" else str(model_path),
                        tokenizer_revision="test-revision",
                        subfolder="media",
                        local_files_only=True,
                        token=False,
                    )
                fallback.assert_not_called()
                self.assertIs(type(restored), type(processor))
                self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])
                self.assertEqual(get_tokenizer.call_args.kwargs["subfolder"], "media")
                self.assertEqual(
                    get_tokenizer.call_args.kwargs["revision"], "test-revision"
                )
                encoder = SimpleNamespace(model_type="glm5_next")
                with self.host_loaders(str(model_path), str(media)) as (fallback, *_):
                    _load_encoder_processors(fallback, encoder, object())
                fallback.assert_not_called()
                self.assertIs(
                    type(encoder.image_processor), type(restored.image_processor)
                )

    def test_qwen_fallback_executes_locked_host_get_processor(self):
        from transformers import (
            AutoConfig,
            Qwen2Tokenizer,
            Qwen2VLConfig,
            Qwen2VLImageProcessor,
            Qwen2VLProcessor,
            Qwen2VLVideoProcessor,
        )

        host_get_processor = self.locked_host_get_processor()
        with TemporaryDirectory() as folder:
            media = Path(folder) / "media"
            media.mkdir()
            template = "{{ messages[0].content }}"
            tokenizer = Qwen2Tokenizer(
                vocab={
                    "<|endoftext|>": 0,
                    "<|image_pad|>": 1,
                    "<|video_pad|>": 2,
                    "hello": 3,
                },
                merges=[],
                chat_template=template,
            )
            tokenizer.add_tokens(["hello"])
            Qwen2VLProcessor(
                Qwen2VLImageProcessor(),
                tokenizer,
                Qwen2VLVideoProcessor(),
                chat_template=template,
            ).save_pretrained(media)
            Qwen2VLConfig().save_pretrained(media)
            self.assertFalse((Path(folder) / "config.json").exists())
            options = {
                "subfolder": "media",
                "local_files_only": True,
                "tokenizer_revision": "test-revision",
                "model_name": folder,
            }
            for probe_legacy_marker in (False, True):
                with self.subTest(probe_legacy_marker=probe_legacy_marker):
                    if probe_legacy_marker:
                        path = media / "processor_config.json"
                        config = json.loads(path.read_text())
                        legacy_image = config.pop("image_processor")
                        legacy_image["processor_class"] = "Glm5NextProcessor"
                        (media / "preprocessor_config.json").write_text(
                            json.dumps(legacy_image)
                        )
                        path.write_text(json.dumps(config))
                    host_only = host_get_processor(folder, **options)
                    config_loader = Mock(wraps=AutoConfig.from_pretrained)
                    with self.host_loaders(
                        folder,
                        folder,
                        load_model_config=config_loader,
                        mock_audio=False,
                    ):
                        original = Mock(wraps=host_get_processor)
                        restored = _get_processor(original, folder, **options)
                    self.assertEqual(config_loader.call_count, int(probe_legacy_marker))
                    original.assert_called_once()
                    for key, value in options.items():
                        self.assertEqual(original.call_args.kwargs[key], value)
                    for loaded in (host_only, restored):
                        self.assertIsInstance(loaded, Qwen2VLProcessor)
                        self.assertEqual(loaded.tokenizer("hello")["input_ids"], [3])
                        self.assertEqual(loaded.chat_template, template)

    def test_glm_service_loads_tokenizer_from_sha_only_cache(self):
        from transformers import AutoConfig, AutoTokenizer, PreTrainedConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        class LegacyGlmConfig(PreTrainedConfig):
            model_type = "glm5_next"

        with (
            TemporaryDirectory() as folder,
            patch.dict(CONFIG_MAPPING._extra_content, {"glm5_next": LegacyGlmConfig}),
        ):
            media, model_id, load_kwargs = self.checkpoint_location(
                folder, cached_repo=True
            )
            revision = load_kwargs.pop("revision")
            self.build_processor().save_pretrained(media)
            LegacyGlmConfig().save_pretrained(media)
            self.assertFalse((media.parents[2] / "refs" / "main").exists())
            with self.assertRaises(OSError):
                AutoTokenizer.from_pretrained(model_id, revision="main", **load_kwargs)
            with self.host_loaders(
                model_id, model_id, load_model_config=AutoConfig.from_pretrained
            ) as (fallback, get_tokenizer, *_):
                loaded = _get_processor(
                    fallback, model_id, tokenizer_revision=revision, **load_kwargs
                )
            fallback.assert_not_called()
            self.assertEqual(get_tokenizer.call_args.kwargs["revision"], revision)
            self.assertEqual(
                get_tokenizer.call_args.kwargs["tokenizer_revision"], revision
            )
            self.assertEqual(loaded.tokenizer("hello")["input_ids"], [3])

    def test_legacy_pil_backend_applies_only_to_image(self):
        from transformers import Qwen2VLImageProcessorPil, Qwen2VLVideoProcessor

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.tokenizer.save_pretrained(directory)
            (directory / "config.json").write_text('{"model_type": "qwen2_vl"}')
            (directory / "preprocessor_config.json").write_text("{}")
            (directory / "video_preprocessor_config.json").write_text("{}")
            for kwargs in (
                {"backend": "pil"},
                {"backend": "tokenizers", "image_backend": "pil"},
            ):
                with self.subTest(kwargs=kwargs):
                    restored = type(processor).from_pretrained(
                        folder, local_files_only=True, **kwargs
                    )
                    self.assertIs(
                        type(restored.image_processor), Qwen2VLImageProcessorPil
                    )
                    self.assertIs(type(restored.video_processor), Qwen2VLVideoProcessor)
                    self.assertNotEqual(
                        restored.tokenizer.init_kwargs.get("backend"), "pil"
                    )
                    if kwargs["backend"] == "tokenizers":
                        self.assertEqual(
                            restored.tokenizer.init_kwargs["backend"], "tokenizers"
                        )

    def test_tokenizer_class_specific_overrides_survive_media_consumption(self):
        from transformers import (
            AutoTokenizer,
            BertConfig,
            BertTokenizer,
            EncoderDecoderConfig,
            Qwen2Config,
        )
        from transformers.models.auto import tokenization_auto

        for source in (
            "tokenizer_class",
            "model_type",
            "auto_map",
            "model_auto_map",
            "missing_model_auto_map",
            "untrusted_tokenizer_auto_map",
            "explicit_tokenizer_type",
            "encoder_decoder",
            "versioned_encoder_decoder",
            "dynamic_auto_config",
            "versioned_bert",
            "fallback_with_name_or_path",
            "media_model_type",
        ):
            with (
                self.subTest(source=source),
                TemporaryDirectory(prefix="glm_tokenizer_fields_") as folder,
            ):
                directory = Path(folder)
                text_path = directory / "text"
                tokenizer = BertTokenizer(
                    vocab={
                        "[PAD]": 0,
                        "[UNK]": 1,
                        "[CLS]": 2,
                        "[SEP]": 3,
                        "[MASK]": 4,
                        "中文": 5,
                        "中": 6,
                        "文": 7,
                    }
                )
                tokenizer.save_pretrained(text_path)
                model_config = BertConfig()
                tokenizer_options = {"subfolder": "text", "trust_remote_code": True}
                if source in (
                    "untrusted_tokenizer_auto_map",
                    "explicit_tokenizer_type",
                ):
                    model_config = Qwen2Config()
                    tokenizer_options["trust_remote_code"] = False
                if source == "explicit_tokenizer_type":
                    tokenizer_options["tokenizer_type"] = "bert"
                if source in ("encoder_decoder", "versioned_encoder_decoder"):
                    model_config = EncoderDecoderConfig.from_encoder_decoder_configs(
                        BertConfig(), BertConfig()
                    )
                if source in ("model_auto_map", "missing_model_auto_map"):
                    model_config.auto_map = {
                        "AutoTokenizer": [None, "model_tokenizer.OtherTokenizer"]
                    }
                    if source == "model_auto_map":
                        (directory / "model_tokenizer.py").write_text(
                            "from transformers import CLIPTokenizer\n"
                            "class OtherTokenizer(CLIPTokenizer):\n"
                            "    pass\n"
                        )
                model_config.save_pretrained(text_path)
                model_path = text_path / "config.json"
                if source in ("versioned_encoder_decoder", "versioned_bert"):
                    versioned_file = "config.5.0.0.json"
                    model_path.rename(text_path / versioned_file)
                    metadata = {"configuration_files": [versioned_file]}
                    if source == "versioned_encoder_decoder":
                        metadata["model_type"] = "encoder-decoder"
                    model_path.write_text(json.dumps(metadata))
                if source == "dynamic_auto_config":
                    model_path.write_text(
                        json.dumps(
                            {
                                "model_type": "encoder-decoder",
                                "auto_map": {
                                    "AutoConfig": "checkpoint_config.BertConfig"
                                },
                            }
                        )
                    )
                    (directory / "checkpoint_config.py").write_text(
                        "from transformers import BertConfig as BaseBertConfig\n"
                        "class BertConfig(BaseBertConfig):\n"
                        "    pass\n"
                    )
                if source == "fallback_with_name_or_path":
                    model_path.write_text('{"model_type": "encoder-decoder"}')
                    tokenizer_options["name_or_path"] = "google/umt5-small"
                config_path = text_path / "tokenizer_config.json"
                config = json.loads(config_path.read_text())
                if source in (
                    "model_type",
                    "encoder_decoder",
                    "versioned_encoder_decoder",
                    "dynamic_auto_config",
                    "versioned_bert",
                    "media_model_type",
                ):
                    config.pop("tokenizer_class")
                if source in (
                    "untrusted_tokenizer_auto_map",
                    "explicit_tokenizer_type",
                ):
                    config["auto_map"] = {
                        "AutoTokenizer": [None, "missing_tokenizer.OtherTokenizer"]
                    }
                if source == "auto_map":
                    config["tokenizer_class"] = "CheckpointTokenizer"
                    config["auto_map"] = {
                        "AutoTokenizer": [None, "checkpoint_text.CheckpointTokenizer"]
                    }
                    (directory / "checkpoint_text.py").write_text(
                        "from transformers import BertTokenizer\n"
                        "from tokenizers.normalizers import BertNormalizer\n"
                        "class CheckpointTokenizer(BertTokenizer):\n"
                        "    def __init__(self, **kwargs):\n"
                        "        super().__init__(**kwargs)\n"
                        "        self.backend_tokenizer.normalizer = BertNormalizer(\n"
                        "            handle_chinese_chars=self.tokenize_chinese_chars\n"
                        "        )\n"
                    )
                config_path.write_text(json.dumps(config))
                (directory / "preprocessor_config.json").write_text(
                    json.dumps(
                        {
                            "image_processor_type": "ClashingImage",
                            "auto_map": {
                                "AutoImageProcessor": "checkpoint_image.ClashingImage"
                            },
                        }
                    )
                )
                (
                    directory / "checkpoint_image.py"
                ).write_text("""from transformers import CLIPImageProcessor

class ClashingImage(CLIPImageProcessor):
    @classmethod
    def from_pretrained(cls, path, tokenize_chinese_chars=None, image_token=None, model_type=None, **kwargs):
        result = super().from_pretrained(path, **kwargs)
        processor = result[0] if isinstance(result, tuple) else result
        processor.runtime_values = (tokenize_chinese_chars, image_token)
        processor.runtime_model_type = model_type
        return result
""")
                variants = [tokenizer_options]
                if source == "encoder_decoder":
                    variants.append({**tokenizer_options, "config": model_config})
                if source == "untrusted_tokenizer_auto_map":
                    variants.append({**tokenizer_options, "trust_remote_code": None})
                for options in variants:
                    with self.subTest(options=options):
                        scoped_override = source == "versioned_encoder_decoder"
                        if scoped_override:
                            options = {**options, "tokenize_chinese_chars": False}
                        native = AutoTokenizer.from_pretrained(
                            folder,
                            local_files_only=True,
                            **({"tokenize_chinese_chars": False} | options),
                        )
                        flat = (
                            {} if scoped_override else {"tokenize_chinese_chars": False}
                        )
                        if source == "media_model_type":
                            flat["model_type"] = "clip"
                        with patch.object(
                            AutoTokenizer,
                            "from_pretrained",
                            wraps=AutoTokenizer.from_pretrained,
                        ) as loader:
                            restored = type(self.build_processor()).from_pretrained(
                                folder,
                                local_files_only=True,
                                trust_remote_code=True,
                                image_token="<sample>",
                                tokenizer_kwargs=options,
                                **flat,
                            )
                        generic_by_name = (
                            source == "fallback_with_name_or_path"
                            and hasattr(
                                tokenization_auto, "MODEL_IDS_TO_TOKENIZERS_BACKEND"
                            )
                        )
                        ids = [6, 7] if generic_by_name else [5]
                        self.assertEqual(
                            restored.image_processor.runtime_values,
                            (None if scoped_override else False, "<sample>"),
                        )
                        self.assertEqual(
                            restored.tokenizer("中文", add_special_tokens=False)[
                                "input_ids"
                            ],
                            ids,
                        )
                        self.assertEqual(restored.tokenizer.image_token, "<sample>")
                        self.assertIs(type(restored.tokenizer), type(native))
                        self.assertEqual(
                            native("中文", add_special_tokens=False)["input_ids"], ids
                        )
                        if source == "auto_map":
                            self.assertEqual(
                                type(restored.tokenizer).__name__, "CheckpointTokenizer"
                            )
                        elif generic_by_name:
                            self.assertIs(
                                type(restored.tokenizer),
                                tokenization_auto.TokenizersBackend,
                            )
                        else:
                            self.assertIs(type(restored.tokenizer), BertTokenizer)
                        if "config" in options:
                            self.assertIs(
                                loader.call_args.kwargs["config"], options["config"]
                            )
                        elif "tokenizer_type" in options:
                            self.assertNotIn("config", loader.call_args.kwargs)
                        else:
                            self.assertIsNotNone(loader.call_args.kwargs["config"])
                        if source == "media_model_type":
                            self.assertEqual(
                                (
                                    restored.image_processor.runtime_model_type,
                                    restored.image_processor.runtime_values[0],
                                ),
                                ("clip", False),
                            )
                            self.assertNotIn("model_type", loader.call_args.kwargs)
                            self.assertEqual(
                                loader.call_args.kwargs["config"].model_type, "bert"
                            )

    def write_tokenizer_selection_checkpoint(
        self, directory, *, config_field=None, dynamic_tokenizer=False
    ):
        from transformers import BertTokenizer

        processor = self.build_processor()
        processor.save_pretrained(directory)
        config_path = directory / "processor_config.json"
        metadata = json.loads(config_path.read_text())
        metadata.pop("image_processor")
        config_path.write_text(json.dumps(metadata))
        BertTokenizer(
            vocab={
                "[PAD]": 0,
                "[UNK]": 1,
                "[CLS]": 2,
                "[SEP]": 3,
                "[MASK]": 4,
                "中文": 5,
                "中": 6,
                "文": 7,
            }
        ).save_pretrained(directory)
        (directory / "preprocessor_config.json").write_text(
            json.dumps(
                {
                    "image_processor_type": "SharedImage",
                    "auto_map": {"AutoImageProcessor": "shared_image.SharedImage"},
                }
            )
        )
        (
            directory / "shared_image.py"
        ).write_text("""from transformers import CLIPImageProcessor

class SharedImage(CLIPImageProcessor):
    @classmethod
    def from_pretrained(cls, path, tokenize_chinese_chars=None, model_type=None,
                        max_width=None, checkpoint_text_budget=None,
                        checkpoint_image_crop_width=None, **kwargs):
        result = super().from_pretrained(path, **kwargs)
        image = result[0] if isinstance(result, tuple) else result
        image.selected_options = (model_type, tokenize_chinese_chars)
        image.max_width = max_width
        image.checkpoint_text_budget = checkpoint_text_budget
        image.checkpoint_image_crop_width = checkpoint_image_crop_width
        return result
""")
        model_config = {"model_type": "plugin_test_unregistered"}
        if config_field:
            model_config["auto_map"] = {"AutoConfig": "selection_config.BertConfig"}
            name, expected = config_field
            (directory / "selection_config.py").write_text(
                "from transformers import BertConfig as BaseBertConfig, PreTrainedConfig\n"
                "class BertConfig(BaseBertConfig):\n"
                "    @classmethod\n"
                "    def from_pretrained(cls, path, **kwargs):\n"
                "        assert 'use_fast' not in kwargs\n"
                "        assert kwargs.get('model_type') != 'clip'\n"
                f"        if kwargs.get({name!r}) is {expected!r}:\n"
                "            return super().from_pretrained(path, **kwargs)\n"
                "        return PreTrainedConfig.from_pretrained(path, **kwargs)\n"
            )
        (directory / "config.json").write_text(json.dumps(model_config))
        tokenizer_path = directory / "tokenizer_config.json"
        tokenizer_config = json.loads(tokenizer_path.read_text())
        tokenizer_config.pop("tokenizer_class")
        if dynamic_tokenizer:
            tokenizer_config["auto_map"] = {
                "AutoTokenizer": [None, "selection_tokenizer.CheckpointTokenizer"]
            }
            (directory / "selection_tokenizer.py").write_text(
                "from transformers import BertTokenizer\n"
                "from tokenizers.normalizers import BertNormalizer\n"
                "class CheckpointTokenizer(BertTokenizer):\n"
                "    def __init__(self, **kwargs):\n"
                "        super().__init__(**kwargs)\n"
                "        self.backend_tokenizer.normalizer = BertNormalizer(\n"
                "            handle_chinese_chars=self.tokenize_chinese_chars\n"
                "        )\n"
            )
        tokenizer_path.write_text(json.dumps(tokenizer_config))
        return type(processor).from_pretrained

    def test_dynamic_config_keeps_shared_tokenizer_override(self):
        from transformers import AutoTokenizer, BertTokenizer

        with TemporaryDirectory() as folder:
            load = self.write_tokenizer_selection_checkpoint(
                Path(folder), config_field=("tokenize_chinese_chars", False)
            )
            native = AutoTokenizer.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=True,
                tokenize_chinese_chars=False,
            )
            restored = load(
                folder,
                local_files_only=True,
                trust_remote_code=True,
                tokenize_chinese_chars=False,
                model_type="clip",
            )
            self.assertEqual(restored.image_processor.selected_options, ("clip", False))
            self.assertIs(type(native), BertTokenizer)
            self.assertIs(type(restored.tokenizer), type(native))
            self.assertEqual(native("中文", add_special_tokens=False)["input_ids"], [5])
            self.assertEqual(
                restored.tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
            )

    def test_tokenizer_mistral_format_respects_installed_version(self):
        from transformers import AutoConfig, AutoTokenizer, BertTokenizer
        from transformers.models.auto import tokenization_auto as auto

        with TemporaryDirectory() as folder:
            load = self.write_tokenizer_selection_checkpoint(
                Path(folder), config_field=("mistral_format", True)
            )
            for use_fast in (True, False):
                with self.subTest(use_fast=use_fast):
                    options = {
                        "mistral_format": True,
                        "tokenize_chinese_chars": False,
                        "use_fast": use_fast,
                        "trust_remote_code": True,
                        "local_files_only": True,
                    }
                    if hasattr(auto, "_use_mistral_format"):
                        sentinel = BertTokenizer.from_pretrained(
                            folder, local_files_only=True
                        )
                        forced = type(
                            "ForcedMistralTokenizer",
                            (BertTokenizer,),
                            {"from_pretrained": Mock(return_value=sentinel)},
                        )
                        class_from_name = auto.tokenizer_class_from_name
                        with (
                            patch.object(
                                auto, "_use_mistral_format", return_value=True
                            ) as probe,
                            patch.object(
                                auto,
                                "tokenizer_class_from_name",
                                side_effect=lambda name: forced
                                if name == "MistralCommonBackend"
                                else class_from_name(name),
                            ),
                            patch.object(AutoConfig, "from_pretrained") as parse,
                        ):
                            self.assertIs(
                                AutoTokenizer.from_pretrained(folder, **options),
                                sentinel,
                            )
                            self.assertIs(
                                load(
                                    folder,
                                    trust_remote_code=True,
                                    tokenizer_kwargs=options,
                                ).tokenizer,
                                sentinel,
                            )
                        parse.assert_not_called()
                        self.assertEqual(probe.call_count, 2)
                        self.assertTrue(
                            all(
                                call.kwargs["mistral_format"]
                                for call in probe.call_args_list
                            )
                        )
                        self.assertEqual(forced.from_pretrained.call_count, 2)
                        self.assertTrue(
                            all(
                                "use_fast" not in call.kwargs
                                for call in forced.from_pretrained.call_args_list
                            )
                        )
                    else:
                        native = AutoTokenizer.from_pretrained(folder, **options)
                        restored = load(
                            folder, trust_remote_code=True, tokenizer_kwargs=options
                        )
                        self.assertIs(type(native), BertTokenizer)
                        self.assertIs(type(restored.tokenizer), type(native))
                        self.assertEqual(
                            native("中文", add_special_tokens=False)["input_ids"], [5]
                        )
                        self.assertEqual(
                            restored.tokenizer("中文", add_special_tokens=False)[
                                "input_ids"
                            ],
                            [5],
                        )
            if hasattr(auto, "_use_mistral_format"):
                with self.assertRaises((ImportError, OSError)) as native_error:
                    AutoTokenizer.from_pretrained(
                        folder,
                        mistral_format=True,
                        local_files_only=True,
                        tokenize_chinese_chars=False,
                    )
                with self.assertRaises(type(native_error.exception)) as plugin_error:
                    load(
                        folder, local_files_only=True, trust_remote_code=True,
                        tokenizer_kwargs={"mistral_format": True},
                        tokenize_chinese_chars=False,
                    )
                self.assertEqual(str(plugin_error.exception), str(native_error.exception))

    def test_dynamic_tokenizer_trust_preserves_media_collision(self):
        from io import StringIO

        from transformers import AutoTokenizer

        for config_field, answer, count, allowed in (
            (None, "y\n", 1, True),
            (None, "n\n", 1, False),
            (None, "", 1, False),
            (("mistral_format", True), "n\ny\n", 2, True),
            (("mistral_format", True), "y\nn\n", 2, False),
        ):
            with (
                self.subTest(answer=answer, config_field=config_field),
                TemporaryDirectory() as folder,
            ):
                load = self.write_tokenizer_selection_checkpoint(
                    Path(folder), config_field=config_field, dynamic_tokenizer=True
                )
                for native in (True, False):
                    with (
                        patch("sys.stdin", StringIO(answer)),
                        redirect_stdout(StringIO()),
                        patch("builtins.input", wraps=input) as prompt,
                    ):

                        def load_tokenizer():
                            if native:
                                return AutoTokenizer.from_pretrained(
                                    folder,
                                    local_files_only=True,
                                    trust_remote_code=None,
                                    tokenize_chinese_chars=False,
                                )
                            return load(
                                folder,
                                local_files_only=True,
                                trust_remote_code=True,
                                tokenizer_kwargs={"trust_remote_code": None},
                                tokenize_chinese_chars=False,
                            ).tokenizer

                        if allowed:
                            tokenizer = load_tokenizer()
                            self.assertEqual(
                                type(tokenizer).__name__, "CheckpointTokenizer"
                            )
                            self.assertEqual(
                                tokenizer("中文", add_special_tokens=False)[
                                    "input_ids"
                                ],
                                [5],
                            )
                        else:
                            with self.assertRaises(ValueError):
                                load_tokenizer()
                        self.assertEqual(prompt.call_count, count)

    def write_gguf_tokenizer_checkpoint(self, directory, architecture="qwen35"):
        from struct import pack

        from transformers import Qwen2Tokenizer, Qwen3_5Tokenizer

        processor = self.build_processor()
        processor.save_pretrained(directory)
        tokenizer_class = Qwen2Tokenizer if architecture == "qwen2" else Qwen3_5Tokenizer
        tokenizer_class(vocab={"a": 0, "<|endoftext|>": 1}, merges=[]).save_pretrained(
            directory
        )
        tokenizer_path = directory / "tokenizer_config.json"
        tokenizer_config = json.loads(tokenizer_path.read_text())
        tokenizer_config.pop("tokenizer_class")
        tokenizer_path.write_text(json.dumps(tokenizer_config))
        metadata = {
            "general.architecture": "qwen35",
            "qwen35.context_length": 128,
            "qwen35.embedding_length": 32,
            "qwen35.attention.head_count": 4,
            "qwen35.attention.head_count_kv": 2,
            "qwen35.attention.key_length": 8,
            "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen35.full_attention_interval": 4,
            "qwen35.ssm.conv_kernel": 4,
            "qwen35.ssm.state_size": 8,
            "qwen35.ssm.group_count": 2,
            "qwen35.ssm.time_step_rank": 4,
            "qwen35.ssm.inner_size": 32,
            "qwen35.block_count": 4,
            "qwen35.rope.freq_base": 10000.0,
            "qwen35.rope.dimension_sections": [2, 1, 1, 0],
            "qwen35.rope.dimension_count": 8,
            "tokenizer.ggml.model": "gpt2",
            "tokenizer.ggml.pre": "qwen35",
            "tokenizer.ggml.tokens": ["a", "<|endoftext|>"],
            "tokenizer.ggml.merges": [],
            "tokenizer.ggml.eos_token_id": 1,
        }
        if architecture == "qwen2":
            metadata = {
                key: value for key, value in metadata.items() if not key.startswith("qwen35.")
            }
            metadata["general.architecture"] = architecture
            metadata["tokenizer.ggml.pre"] = architecture

        def string(value):
            data = value.encode()
            return pack("<Q", len(data)) + data

        data = bytearray(b"GGUF" + pack("<IQQ", 3, 0, len(metadata)))
        for key, value in metadata.items():
            data += string(key)
            if isinstance(value, str):
                data += pack("<I", 8) + string(value)
            elif isinstance(value, int):
                data += pack("<II", 4, value)
            elif isinstance(value, float):
                data += pack("<If", 6, value)
            elif value and isinstance(value[0], int):
                data += pack("<IIQ", 9, 4, len(value)) + pack(f"<{len(value)}I", *value)
            else:
                data += pack("<IIQ", 9, 8, len(value)) + b"".join(map(string, value))
        (directory / "model.gguf").write_bytes(data)
        return type(processor).from_pretrained

    def test_gguf_tokenizer_config_uses_metadata_model_type(self):
        from transformers import AutoTokenizer, Qwen3_5Tokenizer
        from transformers.models.auto import tokenization_auto as auto

        with TemporaryDirectory() as folder:
            load = self.write_gguf_tokenizer_checkpoint(Path(folder))
            for config_kwargs in ({}, {"model_type": "encoder-decoder"}):
                with self.subTest(config_kwargs=config_kwargs):
                    options = {
                        "gguf_file": "model.gguf",
                        "local_files_only": True,
                        **config_kwargs,
                    }
                    if hasattr(auto, "_use_mistral_format"):
                        native = AutoTokenizer.from_pretrained(folder, **options)
                        self.assertIs(type(native), Qwen3_5Tokenizer)
                        self.assertEqual(native("a")["input_ids"], [0])
                        for routed in (options, {"tokenizer_kwargs": options}):
                            restored = load(folder, **routed)
                            self.assertIs(type(restored.tokenizer), type(native))
                            self.assertEqual(restored.tokenizer("a")["input_ids"], [0])
                    else:
                        with self.assertRaises(
                            (ImportError, ValueError)
                        ) as native_error:
                            AutoTokenizer.from_pretrained(folder, **options)
                        with self.assertRaises(
                            type(native_error.exception)
                        ) as plugin_error:
                            load(folder, tokenizer_kwargs=options)
                        self.assertEqual(
                            str(plugin_error.exception), str(native_error.exception)
                        )

    def write_budget_checkpoint(self, directory):
        load = self.write_tokenizer_selection_checkpoint(
            directory,
            config_field=("tokenize_chinese_chars", False),
            dynamic_tokenizer=True,
        )
        (directory / "selection_config.py").write_text(
            "from transformers import BertConfig as BaseBertConfig\n"
            "class BertConfig(BaseBertConfig):\n"
            "    @classmethod\n"
            "    def from_pretrained(cls, path, *, checkpoint_text_budget, **kwargs):\n"
            "        config = super().from_pretrained(path, **kwargs)\n"
            "        config.checkpoint_text_budget = checkpoint_text_budget\n"
            "        return config\n"
        )
        (directory / "selection_tokenizer.py").write_text(
            "from transformers import BertTokenizer\n"
            "from tokenizers.normalizers import BertNormalizer\n"
            "class CheckpointTokenizer(BertTokenizer):\n"
            "    def __init__(self, checkpoint_text_budget, **kwargs):\n"
            "        self.checkpoint_text_budget = checkpoint_text_budget\n"
            "        super().__init__(**kwargs)\n"
            "        self.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=self.tokenize_chinese_chars)\n"
        )
        return load

    def test_scoped_model_type_precedes_dynamic_trust(self):
        from transformers import AutoTokenizer, BertTokenizer

        with TemporaryDirectory() as folder:
            load = self.write_tokenizer_selection_checkpoint(
                Path(folder),
                config_field=("tokenize_chinese_chars", False),
                dynamic_tokenizer=True,
            )
            tokenizer_kwargs = {"model_type": "bert", "trust_remote_code": None}
            with patch("builtins.input", side_effect=["y", "y"]) as prompt:
                native = AutoTokenizer.from_pretrained(
                    folder,
                    local_files_only=True,
                    tokenize_chinese_chars=False,
                    **tokenizer_kwargs,
                )
                prompt.assert_not_called()
            self.assertIs(type(native), BertTokenizer)
            self.assertEqual(native("中文", add_special_tokens=False)["input_ids"], [5])
            for overrides in ({}, {"resample": 0}):
                with (
                    self.subTest(overrides=overrides),
                    patch("builtins.input", side_effect=["y", "y"]) as prompt,
                ):
                    restored = load(
                        folder,
                        local_files_only=True,
                        trust_remote_code=True,
                        tokenize_chinese_chars=False,
                        tokenizer_kwargs=tokenizer_kwargs,
                        **overrides,
                    )
                    prompt.assert_not_called()
                    self.assertIs(type(restored.tokenizer), type(native))
                    self.assertEqual(
                        restored.tokenizer("中文", add_special_tokens=False)[
                            "input_ids"
                        ],
                        [5],
                    )

    def write_two_stage_budget_checkpoint(self, root, variant):
        if variant == "cross_repo":
            load, checkpoint, options = self.write_dataset_tokenizer_checkpoint(root)
            original_code_dir = (
                root
                / "datasets--plugin-tests--tokenizer-code"
                / "snapshots"
                / options["code_revision"]
            )
            revision = "e" * 40
            code_dir = original_code_dir.with_name(revision)
            original_code_dir.rename(code_dir)
            options.update(code_revision=revision, _commit_hash=revision)
        else:
            checkpoint = root
            code_dir = root
            load = self.write_tokenizer_selection_checkpoint(
                checkpoint, dynamic_tokenizer=True
            )
            options = {"trust_remote_code": None}
        metadata = {
            "model_type": "plugin_test_budget",
            "auto_map": {"AutoConfig": "budget_config.BudgetConfig"},
        }
        (checkpoint / "config.json").write_text(json.dumps(metadata))
        (
            checkpoint / "budget_config.py"
        ).write_text("""from transformers import BertTokenizer, PreTrainedConfig

class ImageWidthTokenizer(BertTokenizer):
    def __init__(self, checkpoint_image_crop_width=None, **kwargs):
        super().__init__(**kwargs)

def check_media_isolation(options):
    assert "checkpoint_image_crop_width" not in options

class BudgetConfig(PreTrainedConfig):
    model_type = "plugin_test_budget"

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        budget = kwargs.pop("checkpoint_text_budget")
        if kwargs.get("use_alternate_tokenizer", False):
            return cls(tokenizer_class=ImageWidthTokenizer.__name__)
        check_media_isolation(kwargs)
        return cls(checkpoint_text_budget=budget)
""")
        code = "from transformers import BertTokenizer\nfrom tokenizers.normalizers import BertNormalizer\n\n"
        if variant == "inherited":
            code += """class BudgetTokenizer(BertTokenizer):
    def __init__(self, checkpoint_text_budget, **kwargs):
        self.checkpoint_text_budget = checkpoint_text_budget
        super().__init__(**kwargs)
        self.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=self.tokenize_chinese_chars)

class CheckpointTokenizer(BudgetTokenizer):
    pass
"""
        else:
            code += """class CheckpointTokenizer(BertTokenizer):
    def __init__(self, **kwargs):
        self.checkpoint_text_budget = kwargs.pop("checkpoint_text_budget")
        super().__init__(**kwargs)
        self.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=self.tokenize_chinese_chars)
"""
        (code_dir / "selection_tokenizer.py").write_text(code)
        return load, checkpoint, options

    def two_stage_code_cache(self, root, options):
        from transformers import dynamic_module_utils
        from transformers.models.auto import tokenization_auto as auto

        if "code_revision" not in options or hasattr(auto, "resolve_revision"):
            return nullcontext()
        original = dynamic_module_utils.cached_file

        def cached_code(path, filename, **kwargs):
            if (
                path == "plugin-tests/tokenizer-code"
                and kwargs.get("repo_type") == "dataset"
                and kwargs.get("revision") == options["code_revision"]
            ):
                return str(
                    root
                    / "datasets--plugin-tests--tokenizer-code"
                    / "snapshots"
                    / options["code_revision"]
                    / filename
                )
            return original(path, filename, **kwargs)

        return patch.object(
            dynamic_module_utils, "cached_file", side_effect=cached_code
        )

    def test_two_stage_budget_fields_and_independent_trust(self):
        from transformers import AutoTokenizer

        for variant in ("cross_repo", "inherited", "kwargs"):
            with self.subTest(variant=variant), TemporaryDirectory() as directory:
                root = Path(directory)
                load, checkpoint, options = self.write_two_stage_budget_checkpoint(
                    root, variant
                )
                overrides = {
                    "tokenize_chinese_chars": False,
                    "checkpoint_text_budget": 17,
                }
                with self.two_stage_code_cache(root, options):
                    with patch(
                        "builtins.input", side_effect=["y", "y"]
                    ) as native_prompt:
                        native = AutoTokenizer.from_pretrained(
                            checkpoint, local_files_only=True, **options, **overrides
                        )
                    with patch("builtins.input", side_effect=["y", "y"]) as prompt:
                        restored = load(
                            checkpoint,
                            local_files_only=True,
                            trust_remote_code=True,
                            tokenizer_kwargs=options,
                            **overrides,
                        )
                self.assertEqual(native_prompt.call_count, 2)
                self.assertEqual(prompt.call_count, 2)
                self.assertIs(type(restored.tokenizer), type(native))
                self.assertEqual(
                    type(restored.tokenizer).__name__, "CheckpointTokenizer"
                )
                self.assertEqual(restored.image_processor.checkpoint_text_budget, 17)
                self.assertEqual(
                    restored.tokenizer.checkpoint_text_budget,
                    native.checkpoint_text_budget,
                )
                self.assertEqual(restored.tokenizer.checkpoint_text_budget, 17)
                for tokenizer in (native, restored.tokenizer):
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )

    def write_disk_bert_checkpoint(self, directory):
        load = self.write_tokenizer_selection_checkpoint(
            directory, config_field=("tokenize_chinese_chars", False)
        )
        path = directory / "tokenizer_config.json"
        path.write_text(
            json.dumps(
                json.loads(path.read_text()) | {"tokenizer_class": "BertTokenizer"}
            )
        )
        config_path = directory / "selection_config.py"
        config_path.write_text(
            config_path.read_text().replace(
                "class BertConfig(BaseBertConfig):",
                "def check_media_isolation(options):\n"
                "    assert 'max_width' not in options\n\n"
                "class BertConfig(BaseBertConfig):",
            ).replace(
                "        assert 'use_fast' not in kwargs",
                "        check_media_isolation(kwargs)",
            )
        )
        return load

    def test_unselected_tokenizer_fields_stay_with_image(self):
        from transformers import AutoTokenizer, BertTokenizer

        with TemporaryDirectory() as directory:
            root = Path(directory)
            load, checkpoint, _ = self.write_two_stage_budget_checkpoint(
                root / "budget", "kwargs"
            )
            result = load(
                checkpoint,
                local_files_only=True,
                trust_remote_code=True,
                checkpoint_image_crop_width=64,
                tokenize_chinese_chars=False,
                tokenizer_kwargs={"checkpoint_text_budget": 17},
            )
            self.assertEqual(result.image_processor.checkpoint_image_crop_width, 64)
            self.assertEqual(type(result.tokenizer).__name__, "CheckpointTokenizer")
            self.assertEqual(result.tokenizer.checkpoint_text_budget, 17)
            self.assertEqual(
                result.tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
            )

            checkpoint = root / "markup"
            load = self.write_disk_bert_checkpoint(checkpoint)
            options = {
                "local_files_only": True,
                "trust_remote_code": True,
                "tokenizer_class": "MarkupLMTokenizer",
                "tokenize_chinese_chars": False,
            }
            native = AutoTokenizer.from_pretrained(checkpoint, **options)
            result = load(checkpoint, max_width=64, **options)
            self.assertEqual(result.image_processor.max_width, 64)
            self.assertIs(type(native), BertTokenizer)
            self.assertIs(type(result.tokenizer), type(native))
            self.assertEqual(
                result.tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
            )

    def test_missing_gguf_precedes_tokenizer_json_error(self):
        from transformers import AutoTokenizer

        with TemporaryDirectory() as folder:
            checkpoint = Path(folder)
            processor = self.build_processor()
            processor.save_pretrained(checkpoint)
            (checkpoint / "tokenizer_config.json").write_text("{")
            options = {"gguf_file": "missing.gguf", "local_files_only": True}
            with self.assertRaisesRegex(OSError, "missing.gguf"):
                AutoTokenizer.from_pretrained(checkpoint, **options)
            with self.assertRaisesRegex(OSError, "missing.gguf"):
                type(processor).from_pretrained(checkpoint, resample=0, **options)

    def write_trust_convergence_checkpoint(self, directory, variant):
        from transformers import BertConfig

        load = self.write_tokenizer_selection_checkpoint(
            directory, dynamic_tokenizer=True
        )
        if variant == "static":
            BertConfig().save_pretrained(directory)
            return load

        fallback = "PreTrainedConfig()"
        if variant == "copied":
            check = 'options = dict(kwargs)\n        matched = "tokenize_chinese_chars" in options'
        elif variant == "fallback":
            check = "matched = has_chinese_override(kwargs)"
        else:
            check = 'matched = "tokenize_chinese_chars" in kwargs'
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "plugin_test_unregistered",
                    "auto_map": {"AutoConfig": "trust_config.CheckpointConfig"},
                }
            )
        )
        (
            directory / "trust_config.py"
        ).write_text(f"""from transformers import BertConfig, PreTrainedConfig

def has_chinese_override(options):
    return "tokenize_chinese_chars" in options

class CheckpointConfig(PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        {check}
        if matched:
            return BertConfig()
        return {fallback}
""")
        return load

    def test_tokenizer_prompt_waits_for_config_convergence(self):
        from transformers import AutoTokenizer, BertTokenizer

        for variant in (
            "direct",
            "copied",
            "fallback",
            "static",
        ):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_trust_convergence_checkpoint(Path(folder), variant)
                options = {
                    "local_files_only": True,
                    "tokenize_chinese_chars": False,
                }
                answers = [] if variant == "static" else ["y"]
                with patch("builtins.input", side_effect=answers) as native_prompt:
                    native = AutoTokenizer.from_pretrained(folder, **options)
                with patch("builtins.input", side_effect=answers) as prompt:
                    processor = load(
                        folder,
                        trust_remote_code=True,
                        tokenizer_kwargs={"trust_remote_code": None},
                        **options,
                    )
                self.assertEqual(native_prompt.call_count, len(answers))
                self.assertEqual(prompt.call_args_list, native_prompt.call_args_list)
                self.assertEqual(
                    processor.image_processor.selected_options, (None, False)
                )
                for tokenizer in (native, processor.tokenizer):
                    self.assertIs(type(tokenizer), BertTokenizer)
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )
                if variant == "fallback":
                    with (
                        patch(
                            "builtins.input", side_effect=["n", "n"]
                        ) as native_prompt,
                        self.assertRaises(ValueError) as native_error,
                    ):
                        AutoTokenizer.from_pretrained(folder, **options)
                    with (
                        patch("builtins.input", side_effect=["n", "n"]) as prompt,
                        self.assertRaises(ValueError) as plugin_error,
                    ):
                        load(
                            folder,
                            trust_remote_code=True,
                            tokenizer_kwargs={"trust_remote_code": None},
                            **options,
                        )
                    self.assertEqual(
                        prompt.call_args_list, native_prompt.call_args_list
                    )
                    self.assertEqual(prompt.call_count, 2)
                    self.assertEqual(
                        str(plugin_error.exception), str(native_error.exception)
                    )

    def write_tokenizer_reselection_checkpoint(self, directory, *, require_width=False):
        from transformers import MarkupLMTokenizer

        load = self.write_tokenizer_selection_checkpoint(directory)
        MarkupLMTokenizer(
            tags_dict={"div": 0},
            vocab={"<pad>": 0, "<unk>": 1, "<s>": 2, "</s>": 3, "<mask>": 4, "a": 5},
        ).save_pretrained(directory)
        tokenizer_path = directory / "tokenizer_config.json"
        metadata = json.loads(tokenizer_path.read_text())
        metadata.pop("tokenizer_class")
        tokenizer_path.write_text(json.dumps(metadata))
        (directory / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "plugin_test_unregistered",
                    "auto_map": {"AutoConfig": "reselection_config.CheckpointConfig"},
                }
            )
        )
        select = (
            """        if options.get("max_width") == 64:
            return MarkupLMConfig()
        return PreTrainedConfig()"""
            if require_width
            else "        return MarkupLMConfig()"
        )
        (
            directory / "reselection_config.py"
        ).write_text(f"""from transformers import BertConfig, MarkupLMConfig, PreTrainedConfig

def select_config(options):
    if options.get("tokenize_chinese_chars") is False:
{select}
    return BertConfig()

class CheckpointConfig(PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return select_config(options=dict(kwargs))
""")
        return load

    def test_refreshed_config_reselects_tokenizer_fields(self):
        from transformers import AutoTokenizer, MarkupLMTokenizer

        for require_width in (False, True):
            with (
                self.subTest(require_width=require_width),
                TemporaryDirectory() as folder,
            ):
                load = self.write_tokenizer_reselection_checkpoint(
                    Path(folder), require_width=require_width
                )
                options = {
                    "local_files_only": True,
                    "trust_remote_code": True,
                    "tokenize_chinese_chars": False,
                    "max_width": 64,
                }
                native = AutoTokenizer.from_pretrained(folder, **options)
                processor = load(folder, **options)
                self.assertEqual(processor.image_processor.max_width, 64)
                for tokenizer in (native, processor.tokenizer):
                    self.assertIs(type(tokenizer), MarkupLMTokenizer)
                    encoded = tokenizer(
                        ["a"], xpaths=["/div[123]"], add_special_tokens=False
                    )
                    self.assertEqual(encoded["xpath_subs_seq"][0][0], 64)

    def write_budget_signatures_checkpoint(self, directory, variant):
        load, checkpoint, _ = self.write_two_stage_budget_checkpoint(
            directory, "kwargs"
        )
        if variant == "mixin":
            (
                checkpoint / "budget_config.py"
            ).write_text("""from transformers import PreTrainedConfig

class BudgetMixin:
    def __init__(self, *, checkpoint_text_budget, **kwargs):
        super().__init__(**kwargs)
        self.checkpoint_text_budget = checkpoint_text_budget

class BudgetConfig(BudgetMixin, PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return cls(**kwargs)
""")
        elif variant == "loader":
            (
                checkpoint / "selection_tokenizer.py"
            ).write_text("""from tokenizers.normalizers import BertNormalizer
from transformers import BertTokenizer

class CheckpointTokenizer(BertTokenizer):
    @classmethod
    def from_pretrained(cls, path, *, checkpoint_text_budget, **kwargs):
        tokenizer = super().from_pretrained(path, **kwargs)
        tokenizer.checkpoint_text_budget = checkpoint_text_budget
        tokenizer.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=tokenizer.tokenize_chinese_chars)
        return tokenizer
""")
        else:
            for filename in ("budget_config.py", "selection_tokenizer.py"):
                path = checkpoint / filename
                path.write_text(
                    path.read_text()
                    .replace(
                        'kwargs.pop("checkpoint_text_budget")',
                        'options.pop("checkpoint_text_budget")',
                    )
                    .replace(
                        "        budget = options.pop",
                        "        options = dict(kwargs)\n        budget = options.pop",
                    )
                    .replace(
                        "        self.checkpoint_text_budget = options.pop",
                        "        options = dict(kwargs)\n        self.checkpoint_text_budget = options.pop",
                    )
                )
        return load

    def test_dynamic_budget_reaches_mixin_and_tokenizer_loader(self):
        from transformers import AutoTokenizer

        for variant in ("mixin", "loader", "alias"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_budget_signatures_checkpoint(Path(folder), variant)
                options = {
                    "local_files_only": True,
                    "checkpoint_text_budget": 17,
                    "tokenize_chinese_chars": False,
                }
                with patch("builtins.input", side_effect=["y", "y"]) as native_prompt:
                    native = AutoTokenizer.from_pretrained(folder, **options)
                with patch("builtins.input", side_effect=["y", "y"]) as prompt:
                    processor = load(
                        folder,
                        trust_remote_code=True,
                        tokenizer_kwargs={"trust_remote_code": None},
                        **options,
                    )
                self.assertEqual(prompt.call_args_list, native_prompt.call_args_list)
                self.assertEqual(prompt.call_count, 2)
                self.assertEqual(processor.image_processor.checkpoint_text_budget, 17)
                for tokenizer in (native, processor.tokenizer):
                    self.assertEqual(type(tokenizer).__name__, "CheckpointTokenizer")
                    self.assertEqual(tokenizer.checkpoint_text_budget, 17)
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )

    def write_tokenizer_scope_checkpoint(self, directory):
        load = self.write_disk_bert_checkpoint(directory)
        (directory / "selection_config.py").write_text("""from transformers import MarkupLMConfig

def check_media_isolation(options):
    assert "max_width" not in options

class BertConfig(MarkupLMConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        check_media_isolation(kwargs)
        return super().from_pretrained(path, **kwargs)
""")
        return load

    def test_kwargs_fields_read_simple_copies_and_ignore_shadowed_keys(self):
        from hcu_sglang.multimodal.glm5next.kwargs_fields_glm5next import (
            _kwargs_lookup_keys,
        )

        def loader(**kwargs):
            if False:
                kwargs.get("unreachable")
            options = dict(kwargs).copy()
            options["width"] = 128
            options.get("width")
            options.setdefault("defaulted", False)
            del options["obsolete"]
            options.get("obsolete")
            options.pop("budget")
            options.update(**kwargs.get("overrides", {}))
            assert options.get("positive_guard")
            assert options["non_null"] is not None
            assert options.get("required_with_default", 0) is None
            merged = {**options, "local": True} | {"format": "native"}
            if "required" not in merged:
                return merged["indexed"]
            return dict(kwargs).get("inline"), merged.get("local"), merged["format"]

        self.assertEqual(
            _kwargs_lookup_keys(loader),
            {
                "budget",
                "defaulted",
                "indexed",
                "inline",
                "non_null",
                "obsolete",
                "overrides",
                "positive_guard",
                "required",
                "required_with_default",
            },
        )

    def test_kwargs_fields_follow_explicit_helpers(self):
        from hcu_sglang.multimodal.glm5next.kwargs_fields_glm5next import _loader_fields

        class Parent:
            @staticmethod
            def read(options):
                return options["static_helper"]

        class Loader(Parent):
            @classmethod
            def read_options(cls, options):
                assert "max_width" not in options
                return cls.read(options)

            @classmethod
            def from_pretrained(cls, path, **kwargs):
                return cls.read_options(options=dict(kwargs))

        self.assertEqual(_loader_fields(Loader), {"static_helper"})

    def check_budget_routing(self, folder, load, **media_only):
        from transformers import AutoTokenizer

        options = dict(
            local_files_only=True,
            trust_remote_code=True,
            checkpoint_text_budget=17,
            tokenize_chinese_chars=False,
        )
        native = AutoTokenizer.from_pretrained(folder, **options)
        processor = load(folder, **options, **media_only)
        self.assertEqual(processor.image_processor.checkpoint_text_budget, 17)
        for name, value in media_only.items():
            self.assertEqual(getattr(processor.image_processor, name), value)
        self.assertIs(type(native), type(processor.tokenizer))
        for tokenizer in (native, processor.tokenizer):
            self.assertEqual(type(tokenizer).__name__, "CheckpointTokenizer")
            self.assertEqual(tokenizer.checkpoint_text_budget, 17)
            self.assertEqual(
                tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
            )

    def write_budget_isolation_checkpoint(self, directory, variant):
        load, checkpoint, _ = self.write_two_stage_budget_checkpoint(directory, "kwargs")
        body = {
            "update_fixed": """options = kwargs.copy()
        options.update(max_width=128)
        assert options.pop("max_width") == 128
        budget = options.pop("checkpoint_text_budget")""",
            "update_literal": """options = kwargs.copy()
        options.update({"max_width": 128})
        assert options["max_width"] == 128
        budget = options.pop("checkpoint_text_budget")""",
            "assert": """assert "max_width" not in kwargs or kwargs["max_width"] is None
        budget = kwargs.pop("checkpoint_text_budget")""",
            "assert_get_none": """assert kwargs.get("max_width") is None
        budget = kwargs.pop("checkpoint_text_budget")""",
            "assert_or_get_none": """assert "max_width" not in kwargs or kwargs.get("max_width") is None
        budget = kwargs.pop("checkpoint_text_budget")""",
            "assert_not_get": """assert not kwargs.get("max_width")
        budget = kwargs.pop("checkpoint_text_budget")""",
        }[variant]
        (checkpoint / "budget_config.py").write_text(f"""from transformers import PreTrainedConfig

class BudgetConfig(PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        {body}
        assert "max_width" not in kwargs
        assert budget == 17
        return cls(checkpoint_text_budget=budget)
""")
        return load

    def test_literal_dict_update_keeps_media_width_isolated(self):
        for variant in ("update_fixed", "update_literal"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_budget_isolation_checkpoint(Path(folder), variant)
                self.check_budget_routing(folder, load, max_width=64)

    def test_optional_assertions_keep_media_width_isolated(self):
        for variant in (
            "assert", "assert_get_none", "assert_or_get_none", "assert_not_get"
        ):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_budget_isolation_checkpoint(Path(folder), variant)
                self.check_budget_routing(folder, load, max_width=64)

    def write_loader_mro_checkpoint(self, directory, variant):
        load, checkpoint, _ = self.write_two_stage_budget_checkpoint(
            directory, "kwargs"
        )
        if variant == "config_super":
            (
                checkpoint / "budget_config.py"
            ).write_text("""from transformers import PreTrainedConfig

class ParentConfig(PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, *, checkpoint_text_budget, **kwargs):
        return cls(checkpoint_text_budget=checkpoint_text_budget)

class BudgetConfig(ParentConfig):
    model_type = "plugin_test_budget"

    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return super().from_pretrained(path, **kwargs)
""")
        else:
            forward = {
                "skip_super": "super(SkippedTokenizer, cls).from_pretrained(path, **kwargs)",
                "skip_explicit": "BertTokenizer.from_pretrained.__func__(cls, path, **kwargs)",
            }[variant]
            (
                checkpoint / "selection_tokenizer.py"
            ).write_text(f"""from transformers import BertTokenizer
from tokenizers.normalizers import BertNormalizer

class SkippedTokenizer(BertTokenizer):
    @classmethod
    def from_pretrained(cls, path, *, checkpoint_image_crop_width=None, **kwargs):
        raise AssertionError("The child skips this loader")

class CheckpointTokenizer(SkippedTokenizer):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        return {forward}

    def __init__(self, *, checkpoint_text_budget, **kwargs):
        super().__init__(**kwargs)
        self.checkpoint_text_budget = checkpoint_text_budget
        self.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=self.tokenize_chinese_chars)
""")
        return load

    def test_loader_mro_tracks_forwarded_and_skipped_methods(self):
        for variant in ("config_super", "skip_super", "skip_explicit"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_loader_mro_checkpoint(Path(folder), variant)
                media = (
                    {}
                    if variant == "config_super"
                    else {"checkpoint_image_crop_width": 64}
                )
                self.check_budget_routing(folder, load, **media)

    def test_registered_config_protects_loader_fields_without_auto_map(self):
        from transformers import AutoConfig, AutoTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            load = self.write_loader_mro_checkpoint(directory, "config_super")
            config_class = get_class_from_dynamic_module(
                "budget_config.BudgetConfig", folder
            )
            (directory / "config.json").write_text(
                '{"model_type": "plugin_test_budget"}'
            )
            options = dict(
                local_files_only=True,
                trust_remote_code=True,
                checkpoint_text_budget=17,
                tokenize_chinese_chars=False,
            )
            with patch.dict(CONFIG_MAPPING._extra_content):
                AutoConfig.register(config_class.model_type, config_class)
                native = AutoTokenizer.from_pretrained(folder, **options)
                processor = load(folder, **options)
            self.assertIs(type(native), type(processor.tokenizer))
            self.assertEqual(processor.image_processor.checkpoint_text_budget, 17)
            self.assertEqual(processor.tokenizer.checkpoint_text_budget, 17)
            self.assertEqual(
                processor.tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
            )

    def write_registered_width_checkpoint(self, directory):
        load = self.write_tokenizer_selection_checkpoint(directory)
        (directory / "config.json").write_text('{"model_type": "plugin_test_width"}')
        (
            directory / "width_config.py"
        ).write_text("""from transformers import BertConfig, PreTrainedConfig

class ParentConfig(PreTrainedConfig):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        raise AssertionError("registered configurations load through from_dict")

class WidthConfig(ParentConfig):
    model_type = "plugin_test_width"
    observed_width = None

    @classmethod
    def from_dict(cls, config_dict, *, max_width, **kwargs):
        cls.observed_width = max_width
        return BertConfig()
""")
        return load

    def test_registered_config_discovers_width_from_from_dict(self):
        from transformers import AutoConfig, AutoTokenizer, BertTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        with TemporaryDirectory() as folder:
            load = self.write_registered_width_checkpoint(Path(folder))
            config = get_class_from_dynamic_module("width_config.WidthConfig", folder)
            options = dict(
                local_files_only=True,
                trust_remote_code=True,
                tokenize_chinese_chars=False,
                max_width=64,
            )
            with patch.dict(CONFIG_MAPPING._extra_content):
                AutoConfig.register(config.model_type, config)
                native = AutoTokenizer.from_pretrained(folder, **options)
                self.assertEqual(config.observed_width, 64)
                config.observed_width = None
                processor = load(folder, **options)
            self.assertEqual(config.observed_width, 64)
            self.assertEqual(processor.image_processor.max_width, 64)
            for tokenizer in (native, processor.tokenizer):
                self.assertIs(type(tokenizer), BertTokenizer)
                self.assertEqual(
                    tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                )

    def write_bound_loaders_checkpoint(self, directory, variant):
        load = self.write_loader_mro_checkpoint(directory, "config_super")
        if variant in {"config", "both"}:
            path = directory / "budget_config.py"
            path.write_text(
                path.read_text().replace(
                    "        return super().from_pretrained(path, **kwargs)",
                    "        load = super().from_pretrained\n        return load(path, **kwargs)",
                )
            )
        if variant in {"tokenizer", "both"}:
            (
                directory / "selection_tokenizer.py"
            ).write_text("""from transformers import BertTokenizer
from tokenizers.normalizers import BertNormalizer

class BudgetTokenizer(BertTokenizer):
    @classmethod
    def from_pretrained(cls, path, *, checkpoint_text_budget, **kwargs):
        tokenizer = super().from_pretrained(path, **kwargs)
        tokenizer.checkpoint_text_budget = checkpoint_text_budget
        tokenizer.backend_tokenizer.normalizer = BertNormalizer(handle_chinese_chars=tokenizer.tokenize_chinese_chars)
        return tokenizer

class CheckpointTokenizer(BudgetTokenizer):
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        load = super().from_pretrained
        return load(path, **kwargs)
""")
        return load

    def test_bound_configuration_and_tokenizer_loaders(self):
        for variant in ("config", "tokenizer", "both"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_bound_loaders_checkpoint(Path(folder), variant)
                self.check_budget_routing(folder, load)

    def write_registered_override_checkpoint(self, directory, variant):
        load = self.write_tokenizer_selection_checkpoint(directory)
        metadata = {"model_type": "plugin_test_override"}
        if variant == "ministral":
            metadata = {"model_type": "mistral", "layer_types": ["sliding_attention"]}
        elif variant == "metadata":
            metadata["max_width"] = 12
        body = {
            "metadata": "",
            "mapped_attribute": """    attribute_map = {"max_width": "width"}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.width = 12
""",
            "ministral": """    @classmethod
    def from_dict(cls, config_dict, *, max_width, **kwargs):
        from transformers import BertConfig

        config = super().from_dict({**config_dict, "max_width": 12}, max_width=max_width, **kwargs)
        assert config.max_width == max_width
        return BertConfig()
""",
        }[variant]
        model_type = "ministral" if variant == "ministral" else "plugin_test_override"
        (directory / "config.json").write_text(json.dumps(metadata))
        (
            directory / "override_config.py"
        ).write_text(f"""from transformers import PreTrainedConfig

class OverrideConfig(PreTrainedConfig):
    model_type = {model_type!r}
    observed = []

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if name in ("max_width", "width"):
            type(self).observed.append(value)
            self.tokenizer_class = "BertTokenizer" if value == 64 else None
{body}
""")
        return load

    def test_registered_config_reapplies_overrides_and_follows_ministral_remap(self):
        from transformers import AutoConfig, AutoTokenizer, BertTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        for variant in ("metadata", "mapped_attribute", "ministral"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_registered_override_checkpoint(Path(folder), variant)
                config = get_class_from_dynamic_module(
                    "override_config.OverrideConfig", folder
                )
                options = dict(
                    local_files_only=True,
                    trust_remote_code=True,
                    tokenize_chinese_chars=False,
                    max_width=64,
                )
                with patch.dict(CONFIG_MAPPING._extra_content):
                    AutoConfig.register(config.model_type, config, exist_ok=True)
                    native = AutoTokenizer.from_pretrained(folder, **options)
                    self.assertIn((12, 64), zip(config.observed, config.observed[1:]))
                    config.observed.clear()
                    restored = load(folder, **options)
                    self.assertIn((12, 64), zip(config.observed, config.observed[1:]))
                self.assertEqual(restored.image_processor.max_width, 64)
                for tokenizer in (native, restored.tokenizer):
                    self.assertIs(type(tokenizer), BertTokenizer)
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )

    def write_forwarded_metadata_checkpoint(self, directory, variant):
        load = self.write_registered_override_checkpoint(
            directory, "mapped_attribute" if variant != "deleted" else "metadata"
        )
        path = directory / "override_config.py"
        code = path.read_text().replace("self.width = 12", 'setattr(self, "width", 12)')
        if variant == "deleted":
            body = """        config_dict.pop("max_width", None)
        assert "max_width" not in kwargs
        super().from_dict(config_dict, **kwargs)
        return BertConfig()"""
            code = code.replace(
                "import PreTrainedConfig", "import BertConfig, PreTrainedConfig"
            )
            code += f"\n    @classmethod\n    def from_dict(cls, config_dict, **kwargs):\n{body}\n"
        path.write_text(code)
        return load

    def test_from_dict_tracks_setattr_and_forwarded_metadata(self):
        from transformers import AutoConfig, AutoTokenizer, BertTokenizer
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        for variant in ("setattr", "deleted"):
            with self.subTest(variant=variant), TemporaryDirectory() as folder:
                load = self.write_forwarded_metadata_checkpoint(Path(folder), variant)
                config = get_class_from_dynamic_module(
                    "override_config.OverrideConfig", folder
                )
                options = dict(
                    local_files_only=True,
                    trust_remote_code=True,
                    tokenize_chinese_chars=False,
                )
                with patch.dict(CONFIG_MAPPING._extra_content):
                    AutoConfig.register(config.model_type, config)
                    width = {"max_width": 64} if variant == "setattr" else {}
                    native = AutoTokenizer.from_pretrained(folder, **options, **width)
                    config.observed.clear()
                    processor = load(folder, **options, max_width=64)
                    self.assertEqual(64 in config.observed, variant == "setattr")
                self.assertEqual(processor.image_processor.max_width, 64)
                for tokenizer in (native, processor.tokenizer):
                    self.assertIs(type(tokenizer), BertTokenizer)
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )

    def test_config_does_not_inherit_unselected_tokenizer_fields(self):
        from transformers import AutoTokenizer, BertTokenizer

        with TemporaryDirectory() as folder:
            load = self.write_tokenizer_scope_checkpoint(Path(folder))
            options = {
                "local_files_only": True,
                "trust_remote_code": True,
                "tokenize_chinese_chars": False,
            }
            native = AutoTokenizer.from_pretrained(folder, **options)
            processor = load(folder, max_width=64, **options)
            self.assertEqual(processor.image_processor.max_width, 64)
            for tokenizer in (native, processor.tokenizer):
                self.assertIs(type(tokenizer), BertTokenizer)
                self.assertEqual(
                    tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                )

    def test_checkpoint_tokenizer_fields_ignore_unrelated_classes(self):
        from transformers import (
            AutoTokenizer,
            BertConfig,
            BertTokenizer,
            PreTrainedConfig,
        )
        from transformers.models.auto import tokenization_auto as auto

        class UnrelatedConfig(PreTrainedConfig):
            model_type = "plugin_test_unrelated"

        class UnrelatedTokenizer(BertTokenizer):
            def __init__(self, model_type=None, **kwargs):
                super().__init__(**kwargs)

        with TemporaryDirectory() as folder:
            local = Path(folder) / "static_bert"
            load = self.write_tokenizer_selection_checkpoint(local)
            BertConfig().save_pretrained(local)

            def check():
                processor = load(
                    local,
                    local_files_only=True,
                    trust_remote_code=True,
                    model_type="clip",
                    tokenize_chinese_chars=False,
                )
                self.assertIs(type(processor.tokenizer), BertTokenizer)
                self.assertEqual(
                    processor.image_processor.selected_options, ("clip", False)
                )
                self.assertEqual(
                    processor.tokenizer("中文", add_special_tokens=False)["input_ids"],
                    [5],
                )

            check()
            with (
                patch.dict(auto.TOKENIZER_MAPPING._extra_content),
                patch.dict(auto.REGISTERED_TOKENIZER_CLASSES),
            ):
                AutoTokenizer.register(
                    UnrelatedConfig, tokenizer_class=UnrelatedTokenizer
                )
                check()

            dynamic = Path(folder) / "with_markup"
            load = self.write_tokenizer_selection_checkpoint(
                dynamic, config_field=("tokenize_chinese_chars", False)
            )
            (dynamic / "selection_config.py").write_text(
                "from transformers import BertConfig as BaseBertConfig\n"
                "def check_media_isolation(options):\n"
                "    assert 'max_width' not in options\n"
                "class BertConfig(BaseBertConfig):\n"
                "    @classmethod\n"
                "    def from_pretrained(cls, path, **kwargs):\n"
                "        check_media_isolation(kwargs)\n"
                "        return super().from_pretrained(path, **kwargs)\n"
            )
            self.assertIn("markuplm", auto.TOKENIZER_MAPPING_NAMES)
            for options, ids in (
                ({}, [6, 7]),
                ({"tokenize_chinese_chars": False}, [5]),
            ):
                processor = load(
                    dynamic,
                    local_files_only=True,
                    trust_remote_code=True,
                    max_width=64,
                    **options,
                )
                self.assertEqual(processor.image_processor.max_width, 64)
                self.assertNotIn("max_width", processor.tokenizer.init_kwargs)
                saved = dynamic / "reexport"
                processor.save_pretrained(saved)
                saved_options = json.loads((saved / "tokenizer_config.json").read_text())
                self.assertNotIn("max_width", saved_options)
                self.assertIs(type(processor.tokenizer), BertTokenizer)
                self.assertEqual(
                    processor.tokenizer("中文", add_special_tokens=False)["input_ids"],
                    ids,
                )

    def test_declared_dynamic_tokenizer_keeps_checkpoint_budget(self):
        from transformers import AutoTokenizer

        with TemporaryDirectory() as folder:
            load = self.write_budget_checkpoint(Path(folder))
            native = AutoTokenizer.from_pretrained(
                folder,
                local_files_only=True,
                trust_remote_code=True,
                checkpoint_text_budget=17,
                tokenize_chinese_chars=False,
            )
            for scoped in (False, True):
                options = (
                    {"tokenizer_kwargs": {"checkpoint_text_budget": 17}}
                    if scoped
                    else {}
                )
                processor = load(
                    folder,
                    local_files_only=True,
                    trust_remote_code=True,
                    checkpoint_text_budget=11 if scoped else 17,
                    tokenize_chinese_chars=False,
                    **options,
                )
                self.assertEqual(
                    processor.image_processor.checkpoint_text_budget,
                    11 if scoped else 17,
                )
                self.assertIs(type(processor.tokenizer), type(native))
                self.assertEqual(processor.tokenizer.checkpoint_text_budget, 17)
                self.assertEqual(
                    native("中文", add_special_tokens=False)["input_ids"], [5]
                )
                self.assertEqual(
                    processor.tokenizer("中文", add_special_tokens=False)["input_ids"],
                    [5],
                )

    def write_dataset_tokenizer_checkpoint(self, root):
        checkpoint = root / "checkpoint"
        load = self.write_tokenizer_selection_checkpoint(
            checkpoint, dynamic_tokenizer=True
        )
        sha = "c" * 40
        repo = root / "datasets--plugin-tests--tokenizer-code" / "snapshots" / sha
        repo.mkdir(parents=True)
        (checkpoint / "selection_tokenizer.py").replace(repo / "selection_tokenizer.py")
        path = checkpoint / "tokenizer_config.json"
        config = json.loads(path.read_text())
        config["auto_map"]["AutoTokenizer"][1] = (
            "plugin-tests/tokenizer-code--selection_tokenizer.CheckpointTokenizer"
        )
        path.write_text(json.dumps(config))
        return (
            load,
            checkpoint,
            {
                "repo_type": "dataset",
                "cache_dir": str(root),
                "code_revision": sha,
                "_commit_hash": sha,
                "trust_remote_code": None,
            },
        )

    def test_dynamic_tokenizer_forwards_dataset_and_code_revision(self):
        from io import StringIO

        from transformers import AutoTokenizer, dynamic_module_utils
        from transformers.models.auto import tokenization_auto as auto

        with TemporaryDirectory() as folder:
            load, checkpoint, options = self.write_dataset_tokenizer_checkpoint(
                Path(folder)
            )
            cached_file = dynamic_module_utils.cached_file

            def cached_code(path, filename, **kwargs):
                if path == "plugin-tests/tokenizer-code":
                    if (
                        kwargs.get("repo_type") == "dataset"
                        and kwargs.get("revision") == options["code_revision"]
                    ):
                        return str(
                            Path(folder)
                            / "datasets--plugin-tests--tokenizer-code"
                            / "snapshots"
                            / options["code_revision"]
                            / filename
                        )
                return cached_file(path, filename, **kwargs)

            cache = (
                nullcontext()
                if hasattr(auto, "resolve_revision")
                else patch.object(
                    dynamic_module_utils, "cached_file", side_effect=cached_code
                )
            )
            for native in (True, False):
                with (
                    cache,
                    patch("sys.stdin", StringIO("y\n")),
                    redirect_stdout(StringIO()),
                    patch("builtins.input", wraps=input) as prompt,
                    patch.object(
                        dynamic_module_utils,
                        "get_class_from_dynamic_module",
                        wraps=dynamic_module_utils.get_class_from_dynamic_module,
                    ) as preload,
                ):
                    if native:
                        tokenizer = AutoTokenizer.from_pretrained(
                            checkpoint,
                            local_files_only=True,
                            tokenize_chinese_chars=False,
                            **options,
                        )
                    else:
                        tokenizer = load(
                            checkpoint,
                            local_files_only=True,
                            trust_remote_code=True,
                            tokenize_chinese_chars=False,
                            tokenizer_kwargs=options,
                        ).tokenizer
                        self.assertEqual(
                            preload.call_args.kwargs["repo_type"], "dataset"
                        )
                        self.assertEqual(
                            preload.call_args.kwargs["code_revision"],
                            options["code_revision"],
                        )
                        self.assertEqual(
                            preload.call_args.kwargs["_commit_hash"],
                            options["_commit_hash"],
                        )
                    prompt.assert_called_once()
                    self.assertEqual(type(tokenizer).__name__, "CheckpointTokenizer")
                    self.assertEqual(
                        tokenizer("中文", add_special_tokens=False)["input_ids"], [5]
                    )

    def write_cached_gguf_checkpoint(self, root):
        from shutil import copytree
        from tokenizers import Tokenizer, models

        cache = root / "models--plugin-tests--cached-gguf"
        sha = "c" * 40
        snapshot = cache / "snapshots" / sha
        snapshot.mkdir(parents=True)
        load = self.write_gguf_tokenizer_checkpoint(snapshot, architecture="qwen2")
        copytree(
            snapshot, cache / "snapshots" / ("d" * 40), ignore=lambda *_: {"model.gguf"}
        )
        (cache / "refs").mkdir()
        (cache / "refs" / "main").write_text("d" * 40)
        return (
            load,
            "plugin-tests/cached-gguf",
            {
                "cache_dir": str(root),
                "local_files_only": True,
                "gguf_file": "model.gguf",
                "tokenizer_object": Tokenizer(
                    models.BPE({"a": 0, "<|endoftext|>": 1}, [])
                ),
                "repo_type": "model",
                "_commit_hash": sha,
                "user_agent": {"fixture": "gguf"},
            },
        )

    def test_gguf_preflight_keeps_cached_commit_location(self):
        from transformers import AutoTokenizer, Qwen2Tokenizer
        from transformers.models.auto import tokenization_auto as auto

        with TemporaryDirectory() as folder:
            load, model_id, options = self.write_cached_gguf_checkpoint(Path(folder))
            if hasattr(auto, "resolve_revision"):
                for loader in (
                    lambda: AutoTokenizer.from_pretrained(model_id, **options),
                    lambda: load(
                        model_id,
                        cache_dir=folder,
                        local_files_only=True,
                        tokenizer_kwargs=options,
                    ),
                ):
                    with self.assertRaises(OSError):
                        loader()
                options["revision"] = options["_commit_hash"]
            native = AutoTokenizer.from_pretrained(model_id, **options)
            with patch.object(
                auto, "cached_file", wraps=auto.cached_file
            ) as cached_file:
                processor = load(
                    model_id,
                    cache_dir=folder,
                    local_files_only=True,
                    tokenizer_kwargs=options,
                )
            self.assertIs(type(native), Qwen2Tokenizer)
            self.assertIs(type(processor.tokenizer), type(native))
            self.assertEqual(native("a")["input_ids"], [0])
            self.assertEqual(processor.tokenizer("a")["input_ids"], [0])
            for key in ("_commit_hash", "repo_type", "user_agent"):
                self.assertEqual(
                    cached_file.call_args_list[0].kwargs[key], options[key]
                )

    def test_dynamic_tokenizer_config_prompts_once(self):
        from io import StringIO

        from transformers import AutoTokenizer, BertTokenizer
        from transformers.models.auto.tokenization_auto import TokenizersBackend

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.save_pretrained(directory)
            BertTokenizer(
                vocab={
                    "[PAD]": 0,
                    "[UNK]": 1,
                    "[CLS]": 2,
                    "[SEP]": 3,
                    "[MASK]": 4,
                    "中文": 5,
                    "中": 6,
                    "文": 7,
                }
            ).save_pretrained(directory)
            tokenizer_path = directory / "tokenizer_config.json"
            tokenizer_config = json.loads(tokenizer_path.read_text())
            tokenizer_config.pop("tokenizer_class")
            tokenizer_path.write_text(json.dumps(tokenizer_config))
            (directory / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "plugin_test_unregistered",
                        "auto_map": {"AutoConfig": "checkpoint_config.BertConfig"},
                    }
                )
            )
            (directory / "checkpoint_config.py").write_text(
                "from transformers import BertConfig as BaseBertConfig\n"
                "class BertConfig(BaseBertConfig):\n"
                "    pass\n"
            )
            load_processor = type(processor).from_pretrained
            for answer, expected, ids in (
                ("y\n", BertTokenizer, [5]),
                ("n\n", TokenizersBackend, [6, 7]),
                ("", TokenizersBackend, [6, 7]),
            ):
                for media_kwargs in (
                    None,
                    {},
                    {"resample": processor.image_processor.resample},
                ):
                    with (
                        self.subTest(answer=answer, media_kwargs=media_kwargs),
                        patch("sys.stdin", StringIO(answer)),
                        redirect_stdout(StringIO()),
                        patch("builtins.input", wraps=input) as prompt,
                    ):
                        if media_kwargs is None:
                            tokenizer = AutoTokenizer.from_pretrained(
                                directory,
                                local_files_only=True,
                                trust_remote_code=None,
                                tokenize_chinese_chars=False,
                            )
                        else:
                            tokenizer = load_processor(
                                directory,
                                local_files_only=True,
                                tokenizer_kwargs={
                                    "trust_remote_code": None,
                                    "tokenize_chinese_chars": False,
                                },
                                **media_kwargs,
                            ).tokenizer
                        prompt.assert_called_once()
                        self.assertIs(type(tokenizer), expected)
                        self.assertEqual(
                            tokenizer("中文", add_special_tokens=False)["input_ids"],
                            ids,
                        )

    def test_encoder_decoder_fallback_matches_native_tokenizer(self):
        from transformers import (
            AutoTokenizer,
            BertConfig,
            EncoderDecoderConfig,
            PreTrainedConfig,
        )
        from transformers.models.auto.tokenization_auto import TokenizersBackend

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.save_pretrained(directory)
            tokenizer_path = directory / "tokenizer_config.json"
            tokenizer_config = json.loads(tokenizer_path.read_text())
            tokenizer_config.pop("tokenizer_class")
            tokenizer_path.write_text(json.dumps(tokenizer_config))

            generic_config = PreTrainedConfig(
                model_type="encoder-decoder", encoder=None
            )
            bert = BertConfig()
            nested = EncoderDecoderConfig.from_encoder_decoder_configs(bert, bert)
            composite = EncoderDecoderConfig.from_encoder_decoder_configs(nested, bert)
            model_path = directory / "config.json"
            for case, config, model_config in (
                ("generic", generic_config, {}),
                ("missing_encoder", None, {"decoder": bert.to_dict()}),
                ("missing_decoder", None, {"encoder": bert.to_dict()}),
                ("null_encoder", None, {"encoder": None, "decoder": bert.to_dict()}),
                ("null_decoder", None, {"encoder": bert.to_dict(), "decoder": None}),
                ("nested_encoder", None, composite.to_dict()),
            ):
                with self.subTest(case=case):
                    metadata = {"model_type": "encoder-decoder", **model_config}
                    if case == "null_encoder":
                        versioned_config = "config.5.0.0.json"
                        (directory / versioned_config).write_text(json.dumps(metadata))
                        metadata = {
                            "model_type": "encoder-decoder",
                            "configuration_files": [versioned_config],
                        }
                    model_path.write_text(json.dumps(metadata))
                    native_config = config
                    if case in ("null_encoder", "null_decoder"):
                        with self.assertRaises((AttributeError, TypeError)):
                            AutoTokenizer.from_pretrained(
                                directory, local_files_only=True
                            )
                        native_config = PreTrainedConfig.from_pretrained(
                            directory, local_files_only=True
                        )
                    native = AutoTokenizer.from_pretrained(
                        directory, config=native_config, local_files_only=True
                    )
                    with patch.object(
                        AutoTokenizer,
                        "from_pretrained",
                        wraps=AutoTokenizer.from_pretrained,
                    ) as loader:
                        restored = type(processor).from_pretrained(
                            directory,
                            local_files_only=True,
                            resample=processor.image_processor.resample,
                            tokenizer_kwargs={"config": config}
                            if config is not None
                            else {},
                        )
                    if case == "generic":
                        self.assertIs(loader.call_args.kwargs["config"], config)
                    elif case in ("null_encoder", "null_decoder"):
                        fallback = loader.call_args.kwargs["config"]
                        self.assertIs(type(fallback), PreTrainedConfig)
                        self.assertEqual(fallback.encoder, native_config.encoder)
                        self.assertEqual(fallback.decoder, native_config.decoder)
                    else:
                        self.assertIsNotNone(loader.call_args.kwargs["config"])
                    self.assertIs(type(native), TokenizersBackend)
                    self.assertIs(type(restored.tokenizer), type(native))
                    self.assertEqual(native("hello")["input_ids"], [3])
                    self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])

            model_path.write_text(
                '{"model_type": "encoder-decoder", "encoder": [], "decoder": null}'
            )
            with self.assertRaises(TypeError) as native_error:
                AutoTokenizer.from_pretrained(directory, local_files_only=True)
            with self.assertRaises(TypeError) as plugin_error:
                type(processor).from_pretrained(directory, local_files_only=True)
            self.assertEqual(str(plugin_error.exception), str(native_error.exception))

    def test_tokenizer_mapping_tuple_protects_fields_from_both_classes(self):
        from transformers import BertConfig, BertTokenizer
        from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING

        from hcu_sglang.multimodal.glm5next.processing_glm5next import _tokenizer_fields

        class OtherTokenizer(BertTokenizer):
            SPECIAL_TOKENS_ATTRIBUTES = [
                *BertTokenizer.SPECIAL_TOKENS_ATTRIBUTES,
                "checkpoint_token",
            ]

            def __init__(self, checkpoint_option=None, **kwargs):
                super().__init__(**kwargs)

        with TemporaryDirectory() as folder:
            BertConfig().save_pretrained(folder)
            with patch.dict(
                TOKENIZER_MAPPING._extra_content,
                {BertConfig: (BertTokenizer, OtherTokenizer)},
            ):
                fields = _tokenizer_fields(
                    folder, {}, {"tokenize_chinese_chars": False}
                )
            self.assertTrue(
                {"tokenize_chinese_chars", "checkpoint_option", "checkpoint_token"}
                <= fields
            )

    def test_scoped_media_config_selection_precedes_component_loading(self):
        from transformers import Qwen2VLImageProcessor, Qwen2VLVideoProcessor

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.save_pretrained(directory)
            (directory / "alt_preprocessor.json").write_text(
                json.dumps(
                    {
                        "image_processor_type": "Qwen2VLImageProcessor",
                        "patch_size": 28,
                        "do_normalize": False,
                    }
                )
            )
            media = directory / "media"
            Qwen2VLVideoProcessor(fps=8).save_pretrained(media)
            (media / "alt_video.json").write_text(
                json.dumps(
                    {
                        "video_processor_type": "Qwen2VLVideoProcessor",
                        "fps": 12,
                    }
                )
            )
            self.assertFalse((directory / "video_preprocessor_config.json").exists())
            for filename, fps in ((None, 8), ("alt_video.json", 12)):
                with self.subTest(filename=filename):
                    video_options = {"subfolder": "media"}
                    if filename is not None:
                        video_options["video_processor_filename"] = filename
                    restored = type(processor).from_pretrained(
                        folder,
                        local_files_only=True,
                        image_processor_kwargs={
                            "image_processor_filename": "alt_preprocessor.json"
                        },
                        video_processor_kwargs=video_options,
                    )
                    self.assertIs(type(restored.image_processor), Qwen2VLImageProcessor)
                    self.assertEqual(restored.image_processor.patch_size, 28)
                    self.assertFalse(restored.image_processor.do_normalize)
                    self.assertIs(type(restored.video_processor), Qwen2VLVideoProcessor)
                    self.assertEqual(restored.video_processor.fps, fps)
                    self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])

    def test_explicit_standard_media_filenames_override_nested_configs(self):
        from transformers import Qwen2VLImageProcessor, Qwen2VLVideoProcessor

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor(video=True)
            processor.save_pretrained(directory)
            Qwen2VLImageProcessor(patch_size=28).save_pretrained(directory)
            Qwen2VLVideoProcessor(fps=8).save_pretrained(directory)
            load = type(processor).from_pretrained
            flat = {
                "image_processor_filename": "preprocessor_config.json",
                "video_processor_filename": "video_preprocessor_config.json",
            }
            scoped = {
                "image_processor_kwargs": {
                    "image_processor_filename": flat["image_processor_filename"],
                },
                "video_processor_kwargs": {
                    "video_processor_filename": flat["video_processor_filename"],
                },
            }
            for options in (
                flat,
                scoped,
                {
                    "image_processor_filename": "unused_image.json",
                    "video_processor_filename": "unused_video.json",
                    **scoped,
                },
            ):
                with self.subTest(options=options):
                    restored = load(directory, local_files_only=True, **options)
                    self.assertIs(type(restored.image_processor), Qwen2VLImageProcessor)
                    self.assertEqual(restored.image_processor.patch_size, 28)
                    self.assertIs(type(restored.video_processor), Qwen2VLVideoProcessor)
                    self.assertEqual(restored.video_processor.fps, 8)

            restored = load(directory, local_files_only=True)
            self.assertIs(
                type(restored.image_processor), type(processor.image_processor)
            )
            self.assertEqual(restored.image_processor.patch_size, 14)
            self.assertIs(
                type(restored.video_processor), type(processor.video_processor)
            )
            self.assertEqual(restored.video_processor.fps, 2)

            (directory / flat["video_processor_filename"]).unlink()
            image_file = directory / flat["image_processor_filename"]
            shared = json.loads(image_file.read_text())
            image_file.write_text(
                json.dumps(shared | {"video_processor_type": "Qwen2VLVideoProcessor"})
            )
            for filename in (flat["video_processor_filename"], "missing_video.json"):
                with self.subTest(missing_video=filename):
                    restored = load(
                        directory,
                        local_files_only=True,
                        video_processor_filename=filename,
                    )
                    self.assertIsNone(restored.video_processor)

    def make_tokenizer_revisions(self, folder):
        from transformers import PreTrainedConfig, Qwen2Tokenizer

        media, model_id, location = self.checkpoint_location(folder, cached_repo=True)
        self.build_processor().save_pretrained(media)
        (media / "chat_template.jinja").unlink()
        other = media.parents[1] / ("b" * 40) / "media"
        other.mkdir(parents=True)
        for path, hello_id in ((media, 3), (other, 4)):
            vocab = {
                "<|endoftext|>": 0,
                "<|image|>": 1,
                "<|video|>": 2,
                "hello": hello_id,
            }
            if hello_id == 4:
                vocab["other"] = 3
            tokenizer = Qwen2Tokenizer(vocab=vocab, merges=[])
            tokenizer.add_tokens(["hello"])
            tokenizer.save_pretrained(path)
            PreTrainedConfig().save_pretrained(path)
        (other / "chat_template.jinja").write_text("TEMPLATE-FROM-B")
        return media, other, model_id, location

    def test_scoped_media_revision_uses_its_own_nested_config(self):
        from transformers import Qwen2VLVideoProcessor

        with TemporaryDirectory() as folder:
            media, model_id, location = self.checkpoint_location(
                folder, cached_repo=True
            )
            processor = self.build_processor(video=True)
            processor.save_pretrained(media)
            (media / "config.json").write_text('{"model_type": ""}')
            other = media.parents[1] / ("b" * 40) / "media"
            other.mkdir(parents=True)
            (other / "processor_config.json").write_text(
                '{"video_processor": {"fps": 11}}'
            )
            (other / "config.json").write_text('{"model_type": "qwen2_vl"}')
            restored = type(processor).from_pretrained(
                model_id,
                video_processor_kwargs={"revision": other.parent.name},
                **location,
            )
            self.assertIs(
                type(restored.image_processor), type(processor.image_processor)
            )
            self.assertIs(type(restored.video_processor), Qwen2VLVideoProcessor)
            self.assertEqual(restored.video_processor.fps, 11)
            self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])

    def test_tokenizer_config_and_vocab_share_resolved_revision(self):
        from transformers import AutoConfig, AutoTokenizer, utils

        with TemporaryDirectory() as folder:
            media, other, model_id, location = self.make_tokenizer_revisions(folder)
            refs = media.parents[2] / "refs"
            refs.mkdir()
            ref = refs / "tokenizer"
            ref.write_text(other.parent.name)
            load_config = AutoConfig.from_pretrained

            def advance_ref(path, **kwargs):
                config = load_config(path, **kwargs)
                if hasattr(utils, "resolve_revision"):
                    ref.write_text(media.parent.name)
                return config

            with (
                patch.object(
                    AutoConfig, "from_pretrained", side_effect=advance_ref
                ) as config,
                patch.object(
                    AutoTokenizer,
                    "from_pretrained",
                    wraps=AutoTokenizer.from_pretrained,
                ) as tokenizer,
            ):
                restored = type(self.build_processor()).from_pretrained(
                    model_id, tokenizer_kwargs={"revision": "tokenizer"}, **location
                )
            config.assert_called_once()
            revision = tokenizer.call_args.kwargs["revision"]
            self.assertEqual(revision, "tokenizer")
            if hasattr(utils, "resolve_revision"):
                self.assertEqual(revision.resolved, other.parent.name)
            self.assertEqual(restored.tokenizer("hello")["input_ids"], [4])

    def test_service_uses_scoped_tokenizer_revision_and_cleanup(self):
        locked_tokenizer = self.locked_host_get_tokenizer()
        with TemporaryDirectory() as folder:
            media, other, model_id, location = self.make_tokenizer_revisions(folder)
            other.rename(other.with_name("text"))
            for scoped_cleanup in (True, False):
                with self.subTest(scoped_cleanup=scoped_cleanup):
                    kwargs = {
                        "tokenizer_kwargs": {
                            "revision": other.parent.name,
                            "subfolder": "text",
                            "tokenizer_mode": "slow",
                            "tokenizer_backend": "huggingface",
                            "trust_remote_code": True,
                        }
                    }
                    cleanup_options = (
                        kwargs["tokenizer_kwargs"] if scoped_cleanup else kwargs
                    )
                    cleanup_options["clean_up_tokenization_spaces"] = True
                    with self.host_loaders(
                        model_id, model_id, load_tokenizer_impl=locked_tokenizer
                    ) as (fallback, load, *_):
                        restored = _get_processor(
                            fallback,
                            model_id,
                            tokenizer_backend="fastokens",
                            **location,
                            **kwargs,
                        )
                    fallback.assert_not_called()
                    self.assertEqual(
                        load.call_args.kwargs["revision"], other.parent.name
                    )
                    self.assertEqual(
                        load.call_args.kwargs["tokenizer_revision"], other.parent.name
                    )
                    self.assertEqual(load.call_args.kwargs["subfolder"], "text")
                    self.assertEqual(load.call_args.kwargs["tokenizer_mode"], "slow")
                    self.assertEqual(
                        load.call_args.kwargs["tokenizer_backend"], "huggingface"
                    )
                    self.assertTrue(load.call_args.kwargs["trust_remote_code"])
                    self.assertNotIn(
                        "clean_up_tokenization_spaces", load.call_args.kwargs
                    )
                    self.assertEqual(restored.tokenizer("hello")["input_ids"], [4])
                    self.assertIs(restored.tokenizer.clean_up_tokenization_spaces, True)
                    self.assertIs(
                        restored.tokenizer.init_kwargs["clean_up_tokenization_spaces"],
                        True,
                    )
                    self.assertEqual(restored.chat_template, "TEMPLATE-FROM-B")

    def test_service_template_fallback_stays_inside_tokenizer_snapshot(self):
        from huggingface_hub import snapshot_download

        locked_tokenizer = self.locked_host_get_tokenizer()
        with TemporaryDirectory() as folder:
            media, other, model_id, location = self.make_tokenizer_revisions(folder)
            refs = media.parents[2] / "refs"
            other_sha = other.parent.name
            for with_main in (False, True):
                with self.subTest(with_main=with_main):
                    if with_main:
                        refs.mkdir()
                        (refs / "main").write_text(other_sha)
                    with self.host_loaders(
                        model_id,
                        model_id,
                        load_tokenizer_impl=locked_tokenizer,
                        download_impl=lambda path, **kwargs: snapshot_download(
                            path,
                            cache_dir=folder,
                            local_files_only=True,
                            **kwargs,
                        ),
                    ) as (fallback, *_):
                        restored = _get_processor(fallback, model_id, **location)
                    self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])
                    self.assertIsNone(restored.chat_template)
                    self.assertIsNone(restored.tokenizer.chat_template)
            (media / "chat_template.jinja").write_text("TEMPLATE-FROM-A-MEDIA")

            def load_without_template(*args, **kwargs):
                tokenizer = locked_tokenizer(*args, **kwargs)
                tokenizer.chat_template = None
                return tokenizer

            with self.host_loaders(
                model_id, model_id, load_tokenizer_impl=load_without_template
            ) as (fallback, *_):
                restored = _get_processor(fallback, model_id, **location)
            self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])
            self.assertEqual(restored.chat_template, "TEMPLATE-FROM-A-MEDIA")

    def test_model_type_inferred_media_keeps_overrides(self):
        import torch
        from transformers import Qwen2VLImageProcessor, Qwen2VLVideoProcessor

        for cached_repo in (False, True):
            for nested in (False, True):
                with (
                    self.subTest(cached_repo=cached_repo, nested=nested),
                    TemporaryDirectory() as folder,
                ):
                    directory, model_id, load_kwargs = self.checkpoint_location(
                        folder, cached_repo
                    )
                    processor = self.build_processor()
                    processor.tokenizer.save_pretrained(directory)
                    (directory / "config.json").write_text(
                        json.dumps({"model_type": "qwen2_vl"})
                    )
                    if nested:
                        (directory / "processor_config.json").write_text(
                            json.dumps(
                                {
                                    "image_processor": {"do_resize": True},
                                    "video_processor": {"fps": 2},
                                }
                            )
                        )
                    else:
                        (directory / "preprocessor_config.json").write_text("{}")
                        (directory / "video_preprocessor_config.json").write_text("{}")
                    restored = type(processor).from_pretrained(
                        model_id,
                        do_resize=False,
                        patch_size=28,
                        fps=8,
                        padding_side="left",
                        backend="tokenizers",
                        image_backend="torchvision",
                        video_backend="torchvision",
                        **load_kwargs,
                    )
                    self.assertIsInstance(
                        restored.image_processor, Qwen2VLImageProcessor
                    )
                    self.assertIsInstance(
                        restored.video_processor, Qwen2VLVideoProcessor
                    )
                    image = torch.zeros((3, 56, 56), dtype=torch.uint8)
                    output = restored(text="hello", images=image, return_tensors="pt")
                    self.assertEqual(output["image_grid_thw"].tolist(), [[1, 2, 2]])
                    self.assertEqual(output["pixel_values"].shape, (4, 4704))
                    self.assertEqual(restored.video_processor.fps, 8)
                    self.assertEqual(restored.video_processor.patch_size, 28)
                    self.assertNotIn("fps", restored.image_processor.to_dict())
                    self.assertEqual(restored.tokenizer.padding_side, "left")
                    self.assertEqual(restored.tokenizer("hello")["input_ids"], [3])
                    self.assertEqual(
                        restored.tokenizer.init_kwargs["backend"], "tokenizers"
                    )
                    self.assertEqual(restored.video_processor.backend, "torchvision")
                    for key in (
                        "patch_size",
                        "fps",
                        "do_resize",
                        "image_backend",
                        "video_backend",
                    ):
                        self.assertNotIn(key, restored.tokenizer.init_kwargs)

    def test_invalid_video_config_fails_before_shared_fallback(self):
        from transformers import Qwen2VLImageProcessor, Qwen2VLVideoProcessor

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            processor = self.build_processor()
            processor.tokenizer.save_pretrained(directory)
            Qwen2VLImageProcessor().save_pretrained(directory)
            shared_path = directory / "preprocessor_config.json"
            config = json.loads(shared_path.read_text())
            for shared_video in (False, True):
                if shared_video:
                    config["video_processor_type"] = "Qwen2VLVideoProcessor"
                    shared_path.write_text(json.dumps(config))
                baseline = type(processor).from_pretrained(
                    directory, local_files_only=True
                )
                if shared_video:
                    self.assertIsInstance(
                        baseline.video_processor, Qwen2VLVideoProcessor
                    )
                else:
                    self.assertIsNone(baseline.video_processor)
                video_path = directory / "video_preprocessor_config.json"
                for invalid in ("null", "[]", '"invalid"', "{"):
                    with self.subTest(shared_video=shared_video, invalid=invalid):
                        video_path.write_text(invalid)
                        with self.assertRaisesRegex(
                            ValueError, r"video_preprocessor_config\.json"
                        ):
                            type(processor).from_pretrained(
                                directory, local_files_only=True
                            )
                video_path.unlink()

    def test_video_resize_modes_use_the_configured_resample(self):
        import torch
        from torchvision.transforms.v2 import functional as F
        from transformers.image_utils import PILImageResampling

        from hcu_sglang.multimodal.glm5next import Glm5nextVideoProcessor

        frames = (
            (torch.arange(2 * 3 * 31 * 37) % 251).to(torch.uint8).view(2, 3, 31, 37)
        )
        for mode, content_size in (("resize", (56, 56)), ("pad", (46, 56))):
            with self.subTest(mode=mode):
                processor = Glm5nextVideoProcessor(
                    **self.media_settings,
                    resize_mode=mode,
                    resample=PILImageResampling.BICUBIC,
                    do_normalize=False,
                    do_sample_frames=False,
                )
                options = {
                    "return_tensors": "pt",
                    "input_data_format": "channels_first",
                }
                configured = processor(frames, **options)
                bicubic = processor(
                    frames, resample=PILImageResampling.BICUBIC, **options
                )
                bilinear = processor(
                    frames, resample=PILImageResampling.BILINEAR, **options
                )
                reference_frames = F.resize(
                    frames, content_size, F.InterpolationMode.BICUBIC
                )
                if mode == "pad":
                    reference_frames = F.pad(reference_frames, [0, 0, 0, 10])
                reference = processor(reference_frames, do_resize=False, **options)
                pixels = configured["pixel_values_videos"]
                self.assertEqual(configured["video_grid_thw"].tolist(), [[1, 4, 4]])
                self.assertEqual(pixels.numel(), 18816)
                self.assertTrue(torch.equal(pixels, reference["pixel_values_videos"]))
                self.assertTrue(torch.equal(pixels, bicubic["pixel_values_videos"]))
                delta = (pixels - bilinear["pixel_values_videos"]).abs()
                self.assertGreater(delta.count_nonzero().item(), 0)
                print(
                    f"{mode}: {delta.count_nonzero().item()}/{delta.numel()} changed, max={delta.max().item():.8f}"
                )
