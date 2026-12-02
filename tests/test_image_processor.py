from __future__ import annotations

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("IMAGEPRO_DISABLE_REMBG", "1")

from image_processor import (
    OUTPUT_IMAGE,
    OUTPUT_SOLID,
    crop_image,
    detect_subject_mask,
    extract_subject,
    extract_subject_from_mask,
    load_image,
    paint_subject_mask,
    remove_background,
    save_png,
    _nearest_border_color_distance,
    _refine_local_model_mask,
    _sample_background_centers,
)


class ImageOutputTests(unittest.TestCase):
    def test_exif_orientation_is_applied_once_before_crop_and_export(self) -> None:
        with TemporaryDirectory() as folder:
            for tag, transform in [(6, Image.Transpose.ROTATE_270), (2, Image.Transpose.FLIP_LEFT_RIGHT)]:
                with self.subTest(orientation=tag):
                    original = Image.new("RGB", (12, 8), "red")
                    original.paste("blue", (0, 0, 4, 8))
                    exif = original.getexif()
                    exif[274] = tag
                    path = Path(folder) / "phone.jpg"
                    original.save(path, exif=exif)
                    with Image.open(path) as raw:
                        expected = raw.transpose(transform).convert("RGBA")
                    image = load_image(path)
                    self.assertEqual(image.size, expected.size)
                    self.assertEqual(image.tobytes(), expected.tobytes())
                    self.assertEqual(image.getexif().get(274, 1), 1)
                    output = Path(folder) / "edited.png"
                    save_png(image, output)
                    reopened = load_image(output)
                    self.assertEqual(reopened.size, expected.size)
                    self.assertEqual(reopened.tobytes(), expected.tobytes())

    def test_color_key_composites_existing_transparency(self) -> None:
        image = Image.new("RGBA", (4, 1))
        image.putdata([(0, 255, 0, 255), (17, 18, 19, 0), (255, 0, 0, 128), (3, 4, 5, 255)])
        blue = (0, 0, 255, 255)
        for mode in [OUTPUT_SOLID, OUTPUT_IMAGE]:
            with self.subTest(mode=mode):
                result = remove_background(
                    image, output_mode=mode, replacement_color=blue[:3],
                    replacement_image=Image.new("RGBA", image.size, blue),
                )
                self.assertEqual(result.removed_pixels, 1)
                self.assertEqual([result.image.getpixel((x, 0)) for x in range(4)],
                                 [blue, blue, (128, 0, 127, 255), (3, 4, 5, 255)])

    def test_subject_mask_and_source_alpha_are_each_applied_once(self) -> None:
        image = Image.new("RGBA", (3, 1))
        image.putdata([(255, 0, 0, 0), (255, 0, 0, 128), (255, 0, 0, 255)])
        mask = Image.new("L", image.size)
        mask.putdata([255, 128, 0])
        blue = (0, 0, 255, 255)
        for mode in [OUTPUT_SOLID, OUTPUT_IMAGE]:
            with self.subTest(mode=mode):
                result = extract_subject_from_mask(
                    image, mask, output_mode=mode, replacement_color=blue[:3],
                    replacement_image=Image.new("RGBA", image.size, blue),
                )
                self.assertEqual([result.image.getpixel((x, 0)) for x in range(3)],
                                 [blue, (64, 0, 191, 255), blue])

    def test_translucent_replacement_keeps_its_alpha(self) -> None:
        image = Image.new("RGBA", (1, 1), (255, 0, 0, 128))
        background = Image.new("RGBA", image.size, (0, 0, 255, 96))
        expected = Image.alpha_composite(background, image)
        mask = Image.new("L", image.size, 255)
        result = extract_subject_from_mask(image, mask, output_mode=OUTPUT_IMAGE,
                                           replacement_image=background)
        self.assertEqual(result.image.tobytes(), expected.tobytes())
        self.assertEqual(background.getpixel((0, 0)), (0, 0, 255, 96))

    def test_blocked_border_distance_matches_full_array_across_a_block_boundary(self) -> None:
        rng = np.random.default_rng(42)
        # A non-contiguous RGB view mirrors an RGBA import with its alpha sliced off.
        rgba = rng.integers(0, 256, size=(251, 281, 4), dtype=np.uint8)
        pixels = rgba[:, :, :3]
        border = max(1, int(min(pixels.shape[:2]) * 0.08))
        edges = [pixels[:border], pixels[-border:], pixels[:, :border], pixels[:, -border:]]
        samples = np.concatenate([edge.reshape(-1, 3) for edge in edges]).astype(np.float32)
        for count in (8, 10):
            with self.subTest(centers=count):
                centers = _sample_background_centers(samples, count)
                expected = np.linalg.norm(pixels[:, :, None, :] - centers, axis=3).min(axis=2)
                result = _nearest_border_color_distance(pixels, count)
                np.testing.assert_array_equal(result, expected)

    def test_color_distance_is_inclusive_and_does_not_overflow(self) -> None:
        image = Image.new("RGB", (3, 1))
        image.putdata([(3, 4, 0), (4, 4, 0), (255, 255, 255)])
        for tolerance, count in [(4, 0), (5, 1), (6, 2), (441, 2), (442, 3)]:
            with self.subTest(tolerance=tolerance):
                result = remove_background(image, background_color=(0, 0, 0), tolerance=tolerance)
                self.assertEqual(result.removed_pixels, count)

    def test_failed_png_encoding_preserves_existing_file(self) -> None:
        def fail_mid_write(_image, destination, **_options):
            if hasattr(destination, "write"):
                destination.write(b"partial")
            else:
                Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

        with TemporaryDirectory() as folder:
            path = Path(folder) / "edited.png"
            Image.new("RGB", (1, 1), "blue").save(path)
            original_bytes = path.read_bytes()
            with patch.object(Image.Image, "save", fail_mid_write):
                with self.assertRaisesRegex(OSError, "disk full"):
                    save_png(Image.new("RGB", (1, 1), "red"), path)
            self.assertEqual(path.read_bytes(), original_bytes)
            self.assertEqual(list(Path(folder).iterdir()), [path])


class CropImageTests(unittest.TestCase):
    def test_crop_image_returns_selected_box_as_rgba(self) -> None:
        image = Image.new("RGB", (4, 3), "white")
        image.putpixel((1, 1), (255, 0, 0))
        image.putpixel((2, 1), (0, 255, 0))

        cropped = crop_image(image, (1, 1, 3, 2))

        self.assertEqual(cropped.mode, "RGBA")
        self.assertEqual(cropped.size, (2, 1))
        self.assertEqual(cropped.getpixel((0, 0)), (255, 0, 0, 255))
        self.assertEqual(cropped.getpixel((1, 0)), (0, 255, 0, 255))

    def test_crop_image_rejects_out_of_bounds_box(self) -> None:
        image = Image.new("RGBA", (4, 3), "white")

        with self.assertRaises(ValueError):
            crop_image(image, (0, 0, 5, 3))

    def test_crop_image_rejects_empty_box(self) -> None:
        image = Image.new("RGBA", (4, 3), "white")

        with self.assertRaises(ValueError):
            crop_image(image, (2, 1, 2, 3))


class ExtractSubjectTests(unittest.TestCase):
    def test_extract_subject_makes_background_transparent(self) -> None:
        image = Image.new("RGBA", (6, 6), (250, 250, 250, 255))
        image.putpixel((3, 3), (255, 0, 0, 255))

        result = extract_subject(image, [(1, 1), (5, 1), (5, 5), (1, 5)])

        self.assertEqual(result.image.mode, "RGBA")
        self.assertEqual(result.image.getpixel((0, 0))[3], 0)
        self.assertEqual(result.image.getpixel((3, 3)), (255, 0, 0, 255))
        self.assertGreater(result.removed_pixels, 0)

    def test_extract_subject_replaces_background_with_solid_color(self) -> None:
        image = Image.new("RGBA", (6, 6), (255, 0, 0, 255))

        result = extract_subject(
            image,
            [(1, 1), (5, 1), (5, 5), (1, 5)],
            output_mode=OUTPUT_SOLID,
            replacement_color=(10, 20, 30),
        )

        self.assertEqual(result.image.getpixel((0, 0)), (10, 20, 30, 255))
        self.assertEqual(result.image.getpixel((3, 3)), (255, 0, 0, 255))

    def test_extract_subject_replaces_background_with_image(self) -> None:
        image = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
        mask = Image.new("L", (4, 4), 0)
        mask.putpixel((2, 2), 255)
        background = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
        background.putpixel((0, 0), (40, 50, 60, 255))

        result = extract_subject_from_mask(
            image,
            mask,
            output_mode=OUTPUT_IMAGE,
            replacement_image=background,
        )

        self.assertEqual(result.image.getpixel((0, 0)), (40, 50, 60, 255))
        self.assertEqual(result.image.getpixel((2, 2)), (255, 0, 0, 255))

    def test_extract_subject_can_use_background_image_as_canvas(self) -> None:
        image = Image.new("RGBA", (5, 5), (255, 255, 255, 255))
        for y in range(1, 3):
            for x in range(1, 3):
                image.putpixel((x, y), (255, 0, 0, 255))
        mask = Image.new("L", (5, 5), 0)
        for y in range(1, 3):
            for x in range(1, 3):
                mask.putpixel((x, y), 255)
        background = Image.new("RGBA", (8, 6), (10, 20, 30, 255))
        background.putpixel((0, 0), (40, 50, 60, 255))

        result = extract_subject_from_mask(
            image,
            mask,
            output_mode=OUTPUT_IMAGE,
            replacement_image=background,
            subject_position=(5, 3),
            use_replacement_canvas=True,
        )

        self.assertEqual(result.image.size, (8, 6))
        self.assertEqual(result.image.getpixel((0, 0)), (40, 50, 60, 255))
        self.assertEqual(result.image.getpixel((5, 3)), (255, 0, 0, 255))
        self.assertEqual(result.image.getpixel((4, 2)), (10, 20, 30, 255))

    def test_extract_subject_rejects_empty_selection(self) -> None:
        image = Image.new("RGBA", (6, 6), "white")

        with self.assertRaises(ValueError):
            extract_subject(image, [(1, 1), (2, 2)])

    def test_extract_subject_from_mask_uses_mask_alpha(self) -> None:
        image = Image.new("RGBA", (4, 4), (255, 0, 0, 255))
        mask = Image.new("L", (4, 4), 0)
        mask.putpixel((2, 2), 255)

        result = extract_subject_from_mask(image, mask)

        self.assertEqual(result.image.getpixel((0, 0))[3], 0)
        self.assertEqual(result.image.getpixel((2, 2)), (255, 0, 0, 255))

    def test_remove_background_replaces_detected_pixels_with_image(self) -> None:
        image = Image.new("RGBA", (4, 4), (0, 0, 255, 255))
        image.putpixel((2, 2), (255, 0, 0, 255))
        background = Image.new("RGBA", (4, 4), (10, 20, 30, 255))
        background.putpixel((0, 0), (40, 50, 60, 255))

        result = remove_background(
            image,
            background_color=(0, 0, 255),
            tolerance=0,
            output_mode=OUTPUT_IMAGE,
            replacement_image=background,
        )

        self.assertEqual(result.removed_pixels, 15)
        self.assertEqual(result.image.getpixel((0, 0)), (40, 50, 60, 255))
        self.assertEqual(result.image.getpixel((2, 2)), (255, 0, 0, 255))

    def test_detect_subject_mask_finds_center_object(self) -> None:
        image = Image.new("RGBA", (30, 30), (0, 0, 255, 255))
        for y in range(10, 21):
            for x in range(10, 21):
                image.putpixel((x, y), (255, 0, 0, 255))

        mask = detect_subject_mask(image)

        self.assertEqual(mask.mode, "L")
        self.assertGreater(mask.getpixel((15, 15)), 128)
        self.assertLess(mask.getpixel((0, 0)), 128)

    def test_detect_subject_mask_fills_internal_background_colored_holes(self) -> None:
        image = Image.new("RGBA", (60, 60), (0, 0, 255, 255))
        for y in range(14, 47):
            for x in range(14, 47):
                image.putpixel((x, y), (255, 0, 0, 255))
        for y in range(27, 34):
            for x in range(27, 34):
                image.putpixel((x, y), (0, 0, 255, 255))

        mask = detect_subject_mask(image)

        self.assertGreater(mask.getpixel((30, 30)), 128)
        self.assertLess(mask.getpixel((2, 2)), 128)

    def test_detect_subject_mask_bridges_nearby_body_gap(self) -> None:
        image = Image.new("RGBA", (80, 80), (0, 0, 255, 255))
        for y in range(18, 62):
            for x in range(16, 35):
                image.putpixel((x, y), (230, 150, 105, 255))
        for y in range(18, 62):
            for x in range(43, 62):
                image.putpixel((x, y), (230, 150, 105, 255))

        mask = detect_subject_mask(image)

        self.assertGreater(mask.getpixel((39, 40)), 128)
        self.assertLess(mask.getpixel((4, 4)), 128)

    def test_detect_subject_mask_has_softened_edges(self) -> None:
        image = Image.new("RGBA", (60, 60), (0, 0, 255, 255))
        for y in range(14, 47):
            for x in range(14, 47):
                image.putpixel((x, y), (255, 0, 0, 255))

        mask = detect_subject_mask(image)
        histogram = mask.histogram()

        self.assertTrue(
            any(count for value, count in enumerate(histogram) if 0 < value < 255)
        )

    def test_detect_subject_mask_rejects_border_connected_background_leak(self) -> None:
        image = Image.new("RGBA", (90, 80), (235, 225, 205, 255))
        for y in range(18, 72):
            for x in range(28, 68):
                image.putpixel((x, y), (230, 150, 105, 255))
        for y in range(10, 70):
            for x in range(0, 18):
                image.putpixel((x, y), (235, 225, 205, 255))

        mask = detect_subject_mask(image)

        self.assertGreater(mask.getpixel((45, 45)), 128)
        self.assertLess(mask.getpixel((8, 40)), 128)

    def test_model_refinement_keeps_large_background_gaps_open(self) -> None:
        image = Image.new("RGBA", (100, 100), (235, 225, 205, 255))
        image_draw = ImageDraw.Draw(image)
        image_draw.rectangle((10, 10, 90, 90), fill=(225, 145, 105, 255))
        image_draw.rectangle((42, 20, 58, 80), fill=(235, 225, 205, 255))

        raw_mask = Image.new("L", (100, 100), 0)
        mask_draw = ImageDraw.Draw(raw_mask)
        mask_draw.rectangle((10, 10, 90, 90), fill=225)
        mask_draw.rectangle((42, 20, 58, 80), fill=45)

        refined = _refine_local_model_mask(raw_mask, image)

        self.assertGreater(refined.getpixel((25, 50)), 128)
        self.assertGreater(refined.getpixel((75, 50)), 128)
        self.assertLess(refined.getpixel((50, 50)), 128)

    def test_model_refinement_trims_weak_background_colored_fringe(self) -> None:
        image = Image.new("RGBA", (100, 100), (240, 236, 226, 255))
        image_draw = ImageDraw.Draw(image)
        image_draw.rectangle((22, 18, 82, 82), fill=(224, 142, 102, 255))
        image_draw.rectangle((16, 24, 22, 76), fill=(240, 236, 226, 255))

        raw_mask = Image.new("L", (100, 100), 0)
        mask_draw = ImageDraw.Draw(raw_mask)
        mask_draw.rectangle((22, 18, 82, 82), fill=225)
        mask_draw.rectangle((16, 24, 22, 76), fill=118)

        refined = _refine_local_model_mask(raw_mask, image)

        self.assertGreater(refined.getpixel((50, 50)), 128)
        self.assertLess(refined.getpixel((17, 50)), 64)

    def test_paint_subject_mask_adds_and_removes_regions(self) -> None:
        mask = Image.new("L", (10, 10), 0)

        mask = paint_subject_mask(mask, [(5, 5)], radius=2, value=255)
        self.assertEqual(mask.getpixel((5, 5)), 255)

        mask = paint_subject_mask(mask, [(5, 5)], radius=1, value=0)
        self.assertEqual(mask.getpixel((5, 5)), 0)


if __name__ == "__main__":
    unittest.main()
