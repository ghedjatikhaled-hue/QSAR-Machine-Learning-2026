# Historical numerical-verification record

The original exact-sign check failed; the subsequent numerical review accepted the feature-by-feature comparison at 1e-8 without changing the original data or results. All 22 labs subsequently passed a single reference-environment run and all 44 figure pairs were regenerated. See [current verification](projects/VERIFICATION.md).

## Preserved historical record (before the correction)

### Original numerical gate

The advanced replay completed all 4400 Y fits, 10 interpretation-fold fits with 51350 permutation scores, and 224 Random Split fits in Python 3.12.16 with all 24 reference pins. The prefit CYP3A4 and hERG membership/CV digests matched without changing splits or seeds.

**At the time of this historical attempt, full source-library verification was blocked.** The original interpretation aggregate gate reports three mismatches in regression importance sign counts: original negative/zero/positive 520/1/1527 versus the first full replay 513/0/1535. All eight sign changes concern effects smaller than 5.2e-17. All saved scientific arrays/predictions/metrics matched the original study within the frozen 1e-8 tolerance; that does not override the failed count gate.

Repeated prediction with the same local Random Forest and unchanged n_jobs=2 produced roundoff differences up to 2.7e-15. Concurrent tree accumulation is a supported mechanism for unstable exact-zero signs. The original replay did not change the original result, add an epsilon, change n_jobs, or waive any gate. The later numerical review resolved this issue under the documented tolerance; see the current verification record.

The initial source-generated partial clean run passed chapters1–17 and19–22 (21 chapters). Chapter18, final support generation, `run_labs.py --all`, and final dependent figure regeneration were blocked in that attempt. The generated support receipt recorded `complete_advanced_evidence=false` in that attempt; no fallback to the author's private support archive was used. The separate Random Split branch was completed under its own original input/lock gates, with the PI failure retained.

Small operational fixes are documented in the private audit report, including a narrow verified Linux `/dev/null` exception for the teaching-lab guard. All other outside writes, model deserialization and network access remain prohibited in that guard. The new clean partial run and negative guard tests passed after the correction.

This record describes the historical attempt, not the current release. A unified reference-environment test later passed. No single cold download-to-all-labs run or independent external validation is claimed.
