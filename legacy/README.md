# Frozen dissertation experiments

This directory preserves phase-era scripts, R helpers and shell launchers used
to produce the existing research artifacts. Their filenames are intentionally
unchanged apart from the move from `scripts/` to `legacy/`.

They remain executable from the repository root, for example:

```bash
python legacy/phase4_train.py --variant multi_t --name npe_multi_t_245k
```

Use the semantic runners in `scripts/` for new work. The registry records which
legacy implementation backs each reproducible public command. Files here may
be repaired for compatibility, but new models and shared functions belong in
`src/oddrin_npe/`.
