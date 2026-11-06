from language_cartridge.data import load_dictionary, load_test_examples, select_cartridge_words


def test_official_resources_are_available():
    assert len(load_dictionary()) > 2_000
    assert len(load_test_examples()) == 50


def test_test_examples_have_real_references():
    example = load_test_examples()[0]
    assert example.kalamang
    assert example.english
    assert example.kalamang != example.english


def test_cartridge_uses_exactly_available_sentinel_slots():
    words = select_cartridge_words()
    assert len(words) == 100
    assert len(set(words)) == 100
    assert all(word in load_dictionary() for word in words)

