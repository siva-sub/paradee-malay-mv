# Malay G2P files — provenance

These files are copied unchanged from Suarify's Kucing TTS / Kecil TTS
packages so that phonemisation matches the models' training rows:

- `ms_g2p.py`, `ms_norm.py`, `vocab.json`, `lexicon_exceptions.json`,
  `lexicon_en.json` — from Suarify Kucing TTS (code Apache-2.0; `lexicon_en.json`
  pronunciations from misaki, Apache-2.0; `vocab.json` is the Kokoro-82M
  178-symbol vocabulary, Apache-2.0).
- `lexicon_e.json` — from Suarify Kucing/Kecil (CC BY-SA 4.0; derived from
  WikiPron/Wiktionary and g2p-id).

G2P options used by the models and by `inference.py`:
`G2P(stress=False, r='r', diph='glide', final_a='a')`.

See the package `NOTICE` and `licenses/` for full attribution.
