from language_cartridge.data import load_full_dictionary
from language_cartridge.encoder_cartridge import encode_kalamang


def test_full_dictionary_preserves_grammar_entries():
    dictionary = load_full_dictionary()
    assert "=a" in dictionary
    assert "-an" in dictionary
    assert len(dictionary) > 2_500


def test_exact_dictionary_word_is_namespaced():
    entries = sorted(load_full_dictionary())
    assert "<kgv_" in encode_kalamang("mu", entries, morphology=False)

