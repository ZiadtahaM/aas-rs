## What and why

<!-- What does this change, and which issue does it address? -->

## Scoring semantics

- [ ] This PR does not change scoring or aggregation, **or**
- [ ] it does, and `tests/official_fixtures.rs` still passes against fixtures
      regenerated with `scripts/gen_official_fixtures.py` from the pinned
      upstream commit (say which commit in the description).

## Checks

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --all-targets --all-features -- -D warnings`
- [ ] `cargo test --all-targets --all-features`
- [ ] If environment handling changed: `cargo test --test upstream_e2e -- --ignored`
      against a real upstream checkout (paste the result), or say why not.

## Notes for reviewers

<!-- Anything untested, platform-specific, or that makes paid API calls. -->
