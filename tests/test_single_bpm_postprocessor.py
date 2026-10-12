"""Integration tests using installed project dependencies, without model weights."""

from datetime import timedelta
import unittest

from slider import Beatmap, TimingPoint

from config import InferenceConfig
from osuT5.osuT5.inference.postprocessor import BeatmapConfig, Postprocessor
from osuT5.osuT5.tokenizer import Event, EventType


class SingleBpmPostprocessorTests(unittest.TestCase):
    def processor(self, enabled=True, types_first=True):
        args = InferenceConfig(force_single_bpm=enabled)
        args.train.data.types_first = types_first
        return Postprocessor(args)

    def beats(self, types_first=True):
        events = []
        for i in range(32):
            pair = [Event(EventType.MEASURE if i % 4 == 0 else EventType.BEAT, 0),
                    Event(EventType.TIME_SHIFT, i * 500)]
            events.extend(pair if types_first else pair[::-1])
        return events

    def test_both_token_orders_produce_one_redline(self):
        for types_first in (True, False):
            with self.subTest(types_first=types_first):
                timing = self.processor(types_first=types_first).generate_timing(self.beats(types_first))
                self.assertEqual(len(timing), 1)
                self.assertIsNone(timing[0].parent)
                self.assertAlmostEqual(timing[0].ms_per_beat, 500)

    def test_empty_predictions_fail_only_when_enabled(self):
        with self.assertRaises(ValueError):
            self.processor().generate_timing([])
        self.assertEqual(self.processor(enabled=False).generate_timing([]), [])

    def test_generate_cannot_silently_use_default_bpm(self):
        with self.assertRaises(ValueError):
            self.processor().generate([], BeatmapConfig(), timing=[])

    def test_export_roundtrip_preserves_greenlines(self):
        processor = self.processor()
        timing = processor.generate_timing(self.beats())
        timing = processor.set_sv(timedelta(milliseconds=1000), 1.5, timing)
        timing = processor.set_kiai(timedelta(milliseconds=2000), True, timing)
        result = processor.generate([], BeatmapConfig(), timing=timing)
        parsed = Beatmap.parse(result)
        redlines = [tp for tp in parsed.timing_points if tp.parent is None]
        greens = [tp for tp in parsed.timing_points if tp.parent is not None]
        self.assertEqual(len(redlines), 1)
        self.assertTrue(greens)
        self.assertTrue(any(tp.kiai_mode for tp in greens))
        self.assertAlmostEqual(redlines[0].ms_per_beat, 500)

    def test_unmatched_type_first_false_marker_is_not_negative_indexed(self):
        events = [Event(EventType.BEAT, 0)] + self.beats(False)
        timing = self.processor(types_first=False).generate_timing(events)
        self.assertAlmostEqual(timing[0].ms_per_beat, 500)


if __name__ == "__main__":
    unittest.main()
