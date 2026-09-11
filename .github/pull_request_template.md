## Summary

Describe the behavior changed by this pull request.

## Compatibility

- [ ] Data schema and camera order are unchanged, or migration is documented.
- [ ] Checkpoint/LoRA compatibility is unchanged, or migration is documented.
- [ ] Training and inference use the same configuration contract.

## Verification

- [ ] `python scripts/check_open_source_readiness.py`
- [ ] `python -m unittest discover -s tests -v`
- [ ] Relevant model-side tests
- [ ] CUDA/data smoke command and artifact checks, when applicable

## Evidence Level

- [ ] Static validation
- [ ] Engineering smoke
- [ ] Held-out evaluation
