import pytest

from gym_diary.db import LIFTS, LIFTS_BY_BODY_PART
from gym_diary.names import find_lift, is_in_note, is_unclear, lifts_named_in

NAMES = [
    (name, lift)
    for lifts in LIFTS_BY_BODY_PART.values()
    for lift, nicknames in lifts.items()
    for name in (lift, *nicknames)
]


def plural(name):
    if name.endswith("y"):
        return name[:-1] + "ies"
    return name + ("es" if name.endswith(("s", "ch")) and not name.isupper() else "s")


@pytest.mark.parametrize(("name", "lift"), NAMES)
def test_every_name_is_found_however_it_is_written(name, lift):
    for form in (name, plural(name)):
        spaced = form.replace("_", " ")
        for written in (form, spaced, spaced.upper(), spaced.replace(" ", "-")):
            assert find_lift(written) == lift
        assert find_lift(spaced.replace(" ", "")) == lift
        assert not is_unclear(form)


@pytest.mark.parametrize(
    ("written", "lift"),
    [
        ("RDL", "romanian_deadlift"),
        ("RDL's", "romanian_deadlift"),
        ("DL", "deadlift"),
        ("dead lifts", "deadlift"),
        ("ohp", "overhead_press"),
        ("Bench Press", "bench"),
        ("skullcrushers", "skull_crusher"),
        ("lat pull-downs", "lat_pulldown"),
        ("tricep push-downs", "triceps_pushdown"),
        ("chest flys", "chest_fly"),
        ("leg  presses", "leg_press"),
        ("squatted", "squat"),
        ("squatting", "squat"),
        ("benched", "bench"),
        ("Benching", "bench"),
        ("deadlifted", "deadlift"),
        ("dead-lifting", "deadlift"),
    ],
)
def test_common_names(written, lift):
    assert find_lift(written) == lift


@pytest.mark.parametrize("name", ["press", "curl", "bicep curl", "fly", "raise", "chest press"])
@pytest.mark.parametrize("write", [str, str.upper, plural])
def test_unclear_names_stay_unclear_in_the_plural(name, write):
    assert find_lift(write(name)) is None
    assert is_unclear(write(name))


@pytest.mark.parametrize(
    "written",
    [
        "sumo DL",
        "paused RDL",
        "stiff leg deadlift",
        "hack squat",
        "decline bench",
        "bench dips",
        "front squatted",
        "incline benched",
        "romanian deadlifting",
    ],
)
def test_names_with_extra_words_are_not_known(written):
    assert find_lift(written) is None


@pytest.mark.parametrize(
    ("name", "found"),
    [("Leg pres", True), ("leg  PRES", True), ("leg press", False), ("pres", True), ("g", False)],
)
def test_name_must_be_in_the_note_as_whole_words(name, found):
    assert is_in_note(name, "did leg pres, 125x10") is found


@pytest.mark.parametrize("written", ["glute", "glutes", "legs", "barbell"])
def test_unclear_names(written):
    assert find_lift(written) is None
    assert is_unclear(written)


@pytest.mark.parametrize("written", ["made-up squat", "made-up press", "squta", "", " - "])
def test_other_names_are_not_matched_or_unclear(written):
    assert find_lift(written) is None
    assert not is_unclear(written)


@pytest.mark.parametrize(("name", "lift"), NAMES)
def test_every_name_is_found_inside_a_question_as_that_lift_only(name, lift):
    for form in (name, plural(name)):
        for written in (form.replace("_", " "), form.replace("_", "-").upper()):
            assert lifts_named_in(f"What was my best {written} last month?") == {lift}


@pytest.mark.parametrize(
    ("question", "lifts"),
    [
        ("What's the heaviest I've ever deadlifted?", {"deadlift"}),
        ("All my deadlifting since May", {"deadlift"}),
        ("How often have I squatted?", {"squat"}),
        ("The most I benched?", {"bench"}),
        ("Did I bench or do lat pull-downs?", {"bench", "lat_pulldown"}),
        # A longer name is one lift, and the shorter one inside it isn't named.
        ("How much have I romanian deadlifted?", {"romanian_deadlift"}),
        ("When did I last incline bench?", {"incline_bench"}),
        ("How heavy have I close-grip benched?", {"close_grip_bench"}),
        ("Best bulgarian split squat?", {"bulgarian_split_squat"}),
        ("Best romanian deadlift and deadlift?", {"romanian_deadlift", "deadlift"}),
        ("How often did I train?", set()),
        ("How many benches are free, squatters?", {"bench"}),
        ("", set()),
    ],
)
def test_lifts_named_in_a_question(question, lifts):
    assert lifts_named_in(question) == lifts


def test_every_lift_is_covered():
    assert {lift for _, lift in NAMES} == set(LIFTS)
