"""Transcript lines: split at speaker changes and long sentences, using word timestamps."""

from __future__ import annotations

from src.transcript import build_lines, is_invented, reassign_speakers


def words(*items: tuple[float, float, str]) -> list[dict]:
    return [{"start": s, "end": e, "word": w} for s, e, w in items]


def turn(speaker: str, start: float, end: float) -> dict:
    return {"speaker": speaker, "start": start, "end": end}


def seg(ws: list[dict]) -> dict:
    return {"start": ws[0]["start"], "end": ws[-1]["end"], "text": "".join(w["word"] for w in ws).strip(), "words": ws}


def test_one_segment_is_split_where_the_speaker_changes():
    ws = words((0, 0.5, " Onko"), (0.5, 1, " selvä?"), (1.2, 1.6, " On,"), (1.6, 2.2, " kiitos."))
    lines = build_lines({"segments": [seg(ws)]}, [turn("A", 0, 1.1), turn("B", 1.1, 2.5)])
    assert [(x["speaker"], x["text"], x["start"], x["end"]) for x in lines] == [
        ("A", "Onko selvä?", 0, 1), ("B", "On, kiitos.", 1.2, 2.2),
    ]


def test_long_segment_breaks_at_sentence_ends_only():
    ws = words((0, 3, " Yksi"), (3, 6, " kaksi."), (6, 7, " Kolme."), (7, 8, " Neljä"))
    lines = build_lines({"segments": [seg(ws)]}, [])
    # "Kolme." ends a sentence too, but that line is only 1 s long
    assert [x["text"] for x in lines] == ["Yksi kaksi.", "Kolme. Neljä"]
    assert lines[0]["speaker"] is None


def test_short_flip_inside_a_turn_is_ignored():
    ws = words((0, 1, " a"), (1, 1.2, " b"), (1.2, 2, " c"))
    lines = build_lines({"segments": [seg(ws)]}, [turn("A", 0, 1), turn("B", 1, 1.2), turn("A", 1.2, 2)])
    assert [(x["speaker"], x["text"]) for x in lines] == [("A", "a b c")]


def test_word_between_turns_takes_the_nearest_speaker():
    ws = words((2.1, 2.3, " joo"))
    assert build_lines({"segments": [seg(ws)]}, [turn("A", 0, 2), turn("B", 3, 4)])[0]["speaker"] == "A"
    assert build_lines({"segments": [seg(words((9, 9.5, " joo")))]}, [turn("A", 0, 2)])[0]["speaker"] is None


def test_segments_without_words_use_the_largest_overlap():
    t = {"segments": [{"start": 0, "end": 4, "text": " Hei "}]}
    assert build_lines(t, [turn("A", 0, 1), turn("B", 1, 4)]) == [{"start": 0, "end": 4, "text": "Hei", "speaker": "B"}]


def test_text_only_engine_gives_one_line():
    t = {"text": "pelkkä teksti", "segments": [], "duration": 3.5}
    assert build_lines(t, [turn("A", 0, 3)]) == [{"start": 0.0, "end": 3.5, "text": "pelkkä teksti", "speaker": "A"}]
    assert build_lines({"text": "", "segments": []}, []) == []


def test_reassign_keeps_edited_text():
    lines = [{"start": 0, "end": 1, "text": "korjattu", "speaker": "OLD"}]
    assert reassign_speakers(lines, [turn("NEW", 0, 1)]) == [{**lines[0], "speaker": "NEW"}]


def test_first_word_stretched_over_a_pause_goes_to_the_new_speaker():
    ws = words((0, 1, " Kiitos."), (1, 2, " Mukava"), (2, 2.4, " tavata"), (2.4, 3, " teidät."))
    lines = build_lines({"segments": [seg(ws)]}, [turn("A", 0, 1.8), turn("B", 1.9, 3)])
    assert [(x["speaker"], x["text"]) for x in lines] == [("A", "Kiitos."), ("B", "Mukava tavata teidät.")]


def test_interruption_in_the_middle_of_a_sentence_stays_where_it_is():
    ws = words((0, 0.5, " Selvä."), (0.5, 1, " Minä"), (1, 1.5, " luulin"), (1.5, 2, " että"), (2, 2.6, " Niin."))
    lines = build_lines({"segments": [seg(ws)]}, [turn("A", 0, 2), turn("B", 2, 2.6)])
    assert [(x["speaker"], x["text"]) for x in lines] == [("A", "Selvä. Minä luulin että"), ("B", "Niin.")]


def test_lone_punctuation_stays_with_the_word_before_it():
    ws = words((0, 1, " energiaa"), (1, 1.1, " ."), (1.1, 2, " Hei"))
    lines = build_lines({"segments": [seg(ws)]}, [turn("A", 0, 1), turn("B", 1, 2)])
    assert [(x["speaker"], x["text"]) for x in lines] == [("A", "energiaa."), ("B", "Hei")]


def test_lines_without_words_are_left_out():
    segments = [seg(words((0, 1, " Hei."))), seg(words((1, 1.2, "”"))), {"start": 2, "end": 3, "text": " …"}]
    assert [x["text"] for x in build_lines({"segments": segments}, [])] == ["Hei."]


def test_a_paragraph_in_half_a_second_is_invented():
    paragraph = "Arvoisa herra puhemies, minun mielestäni on hyvä, että sinä olet olemassa ja tämä asia etenee."
    assert is_invented(paragraph, 30.2, 30.7)
    assert not is_invented(paragraph, 24.0, 30.0)
    assert not is_invented("Joo, ymmärrän.", 1.0, 1.05)  # timestamps can be this far off
