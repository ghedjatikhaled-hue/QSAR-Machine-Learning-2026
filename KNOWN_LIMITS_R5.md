> Historical R5 snapshot, preserved for audit. R6 resolved the PI numerical acceptance issue; see [current verification and remaining scope](projects/VERIFICATION.md#r5--r6). This text records the original failed gate, not current status.

# Known verification limit — 07A-R5

R5 completed all 4400 Y fits, 10 interpretation-fold fits with 51350 permutation scores, and 224 Random Split fits in Python 3.12.16 with all 24 reference pins. The prefit CYP3A4 and hERG membership/CV digests matched without changing splits or seeds.

**Full source-library verification remains blocked.** The original interpretation aggregate gate reports three mismatches in regression importance sign counts: original negative/zero/positive 520/1/1527 versus R5 513/0/1535. All eight sign changes concern effects smaller than 5.2e-17. All saved scientific arrays/predictions/metrics matched original03C within the frozen 1e-8 tolerance; that does not override the failed count gate.

Repeated prediction with the same local Random Forest and unchanged n_jobs=2 produced roundoff differences up to 2.7e-15. Concurrent tree accumulation is a supported mechanism for unstable exact-zero signs. R5 does not change the original result, add an epsilon, change n_jobs, or waive any gate. A future scientific review must decide how to handle that numerical acceptance issue.

The source-generated partial clean run passed chapters1–17 and19–22 (21 chapters). Chapter18, final support generation, `run_labs.py --all`, and final dependent figure regeneration remain blocked. The generated support receipt stays `complete_advanced_evidence=false`; no fallback to the author's private support archive was used. The separate Random Split branch was completed under its own original input/lock gates, with the PI failure retained.

Small operational fixes are documented in the R5 private audit report, including a narrow verified Linux `/dev/null` exception for the teaching-lab guard. All other outside writes, model deserialization and network access remain prohibited in that guard. The new clean partial run and negative guard tests passed after the correction.

No GitHub integration/public release or09A was performed. Read the standalone R5 report, test results and SHA manifest in the private Drive folder for complete execution evidence; do not describe this version as a fully verified cold end-to-end22lab release.
