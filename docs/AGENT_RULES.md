# AgroSphere agent rules (read first, follow always)

1. Scope: change only what the task names. List every file you will touch BEFORE editing. No refactors, no new dependencies, no renames unless the task says so.
2. Never run git commit, git push, or any command that rewrites history. The owner commits.
3. Never read, print, copy, create or modify: .env files, *.db, *.bak, anything under backend/data/consented_uploads, or API keys. Never touch backend/agrosphere.db. Tests must use the temporary database set in tests/conftest.py.
4. Production code must not know about tests. No pytest detection, no special cases for test runs. Fix tests with fixtures instead.
5. Do not change production behaviour only to make a test pass. If a test and the design disagree, stop and explain which one is wrong.
6. Safety: never loosen chemical, dosage, PHI or refusal checks. Every answer layer must pass through the same grounding code.
7. Do not claim anything is "done", "verified" or "passing" unless you ran the command in this session and pasted its RAW output (do not summarise it). Report failures as failures.
8. Never invent metrics, accuracy numbers or latencies. Numbers in docs or README must come from a command output that you paste.
9. Do not wire models or datasets that are dummies or untrained. Check models/leaf_classifier_meta.json first; "minimal_dummy_cnn" means stop.
10. Finish each task by listing: files changed, commands run with raw output, anything you could not verify, anything you chose not to do.
11. Never run git checkout, git restore, git reset, git clean, git stash or git rm, and never delete files or folders. If something must be removed, tell the owner and stop.
12. Do not download datasets, start training runs, or install or upgrade packages. Do not edit backend/.chroma, backend/data/bm25_index.pkl or anything under models/.
