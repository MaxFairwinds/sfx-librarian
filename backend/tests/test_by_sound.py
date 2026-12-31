"""Search by sound, groups, what is in a sound, layers. Needs no library and no matching model:

    uv run python -m unittest discover tests
"""
import os
import sys
import tempfile
import unittest

_home = tempfile.TemporaryDirectory()
os.environ["SFX_HOME"] = _home.name       # before sfx is imported: nothing here may touch a real library
os.environ["SFX_LIST_FIRST"] = "1"        # and nothing is loaded in the background
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np                                                      # noqa: E402
import soundfile as sf                                                  # noqa: E402

from sfx import assistant, audio, groups, soundcraft, traits            # noqa: E402


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


class Traits(unittest.TestCase):
    def test_file_fits_the_code(self):
        t = traits.Traits()
        self.assertEqual(set(t.names), set(traits.HAS) | set(traits.SIDES))
        self.assertEqual(t.w.shape, (len(t.names), 512))
        for pair in traits.SIDES:
            self.assertLessEqual(t.low[pair], t.cut[pair])
        self.assertEqual(t.read(np.zeros((3, 512), np.float32)).shape, (3, len(t.names)))

    def test_what_a_name_says(self):
        self.assertEqual(traits.said("Church Bell Distant.wav"), {"distant"})
        self.assertEqual(traits.said("Car Door Close 02"), set())          # what the door does, not where the mic was
        self.assertEqual(traits.said("Rope Spin Reverberant"), {"reverberant"})
        self.assertEqual(traits.said("Room Tone INT"), {"indoors"})

    def test_many_names_at_once(self):
        got = traits.said_by(["Bell_Distant_01", "", None, "Door Close", "Two\nlines close up", "Hall INT-Echo"])
        self.assertEqual(got, {0: {"distant"}, 4: {"close"}, 5: {"indoors", "reverberant"}})

    def test_not_measured_adds_nothing(self):
        t = traits.Traits()
        self.assertTrue(np.isfinite(t.lean(traits.figures([(None,) * 5, (-20.0, 900.0, 3.0, 0.01, 1.0)]))).all())

    def test_spans_join_and_come_longest_first(self):
        w = [(0, 10, True), (10, 20, False), (20, 30, True), (30, 40, True)]
        self.assertEqual(traits.spans(w), [(20, 40), (0, 10)])


class Groups(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        middle = unit(rng.standard_normal((3, 64)))
        kinds = ("Tile Scrape", "Lake Lapping", "Dog Bark")
        self.rows = [{"id": i, "name": f"{kinds[i % 3]} {i:02d}.wav", "fx_name": None, "description": None} for i in range(60)]
        self.vecs = {i: unit(middle[i % 3] + .05 * rng.standard_normal(64)).astype(np.float32) for i in range(60)}

    def test_finds_the_kinds_and_names_them(self):
        got = groups.group(self.rows, self.vecs, k=3)
        self.assertEqual(sorted(len(g["ids"]) for g in got), [20, 20, 20])
        self.assertTrue(all(len({i % 3 for i in g["ids"]}) == 1 for g in got))
        self.assertEqual({frozenset(g["label"].split(", ")) for g in got},
                         {frozenset(("tile", "scrape")), frozenset(("lake", "lapping")), frozenset(("dog", "bark"))})

    def test_same_list_same_groups(self):
        a, b = groups.group(self.rows, self.vecs), groups.group(self.rows[::-1], self.vecs)
        self.assertEqual({(g["label"], *g["ids"]) for g in a}, {(g["label"], *g["ids"]) for g in b})
        self.assertEqual(len({g["label"] for g in a}), len(a))
        self.assertEqual(a, groups.group(self.rows, self.vecs))

    def test_short_list_and_sounds_without_a_vector(self):
        self.assertEqual(groups.group(self.rows[:5], self.vecs), [])
        extra = self.rows + [{"id": 99, "name": "New.wav", "fx_name": None, "description": None}]
        self.assertEqual(groups.group(extra, self.vecs)[-1]["ids"], [99])

    def test_titles_leave_out_codes(self):
        self.assertEqual(groups.title({"name": "SPRTGym_Weight Rack Insert 01_B00M_ONE.wav"}), "Weight Rack Insert")
        self.assertEqual(groups.title({"name": "Track 14.wav"}), "")


class Layers(unittest.TestCase):
    def sound(self, name, seconds, level=0.1, sr=48000, channels=1):
        path = os.path.join(_home.name, name)
        sf.write(path, np.full((int(seconds * sr), channels), level, np.float32), sr, subtype="FLOAT")
        return {"path": path, "name": name, "db": 0.0}

    def test_beds_repeat_and_hits_do_not(self):
        x, sr = sf.read(audio.mix([self.sound("long.wav", 25), self.sound("bed.wav", 12, .2), self.sound("hit.wav", 1, .4)]))
        self.assertEqual((sr, x.shape), (48000, (25 * 48000, 2)))
        for at, level in ((.5, .7), (5, .3), (13, .3), (24.5, .3)):
            self.assertAlmostEqual(float(x[int(at * sr), 0]), level, places=3)

    def test_never_over_full_scale(self):
        x, _ = sf.read(audio.mix([self.sound("a.wav", 1, .9), self.sound("b.wav", 1, .8)]))
        self.assertLessEqual(float(np.abs(x).max()), .991)

    def test_levels_parts_and_rates(self):
        a = {**self.sound("c.wav", 12, .5, 44100, 2), "db": -6.0206, "start": 2.0, "end": 3.0}
        x, sr = sf.read(audio.mix([a]))
        self.assertAlmostEqual(len(x) / sr, 1.0, places=2)
        self.assertAlmostEqual(float(x[sr // 2, 0]), .25, places=2)
        with self.assertRaises(ValueError):
            audio.mix([])

    def test_soundcraft_session(self):
        asked = []

        class SoundCraft:
            def run(self, command, args):
                asked.append((command, args))
                seconds = {"long": 60, "bed": 12, "hit": 1}
                if command == "file.import_audio":
                    n = os.path.splitext(args["path"])[0]
                    return {"imported": [{"clip": n, "frames": seconds[n] * 48000}]}
                return {"sample_rate": 48000}

        layers = [{"path": f"{n}.wav", "name": f"{n}.wav", "db": db} for n, db in (("long", 0), ("bed", -12), ("hit", -3))]
        self.assertEqual(soundcraft.build_layers(SoundCraft(), layers), [])
        self.assertEqual([a for c, a in asked if c == "clip.loop"], [{"clips": ["bed"], "length": 60 * 48000}])
        self.assertEqual([a["db"] for c, a in asked if c == "mix.volume"], [-12, -3])


class AssistantArguments(unittest.TestCase):
    def test_traits_however_written(self):
        got = assistant._traits({"has": '["birds", "Water"]', "without": "engines", "place": ["outdoors"], "distance": '"distant"'})
        self.assertEqual(got, {"has": ["birds", "water"], "without": ["engine"], "place": "outdoors", "distance": "distant", "room": None})
        self.assertEqual(assistant._traits({"without": ["trombones"]})["without"], ["trombones"])   # the search says what it takes

    def test_tools_load(self):
        self.assertTrue(assistant._tools(lambda e: None, 1))


if __name__ == "__main__":
    unittest.main()
