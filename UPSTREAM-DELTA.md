# UPSTREAM-DELTA: rebase/v0.18.4-cat

Branch `rebase/v0.18.4-cat` = upstream `FluidInference/FluidAudio` tag `v0.18.4` (commit `e0c6103bc8`, 19 Nov 2026,
20 commits after v0.18.3) plus the Cat's fork commits. It replaces the Cat's pin `d94f4ee7`
(`rebase/v0.18.3-cat`, kept on the remote, never force-pushed). Written 2026-11-28 by w-fluidaudio-v0184 (Claude Opus,
M5), on musa's go of 14:15.

## How it was built

`git cherry-pick v0.18.3..rebase/v0.18.3-cat` onto `v0.18.4`: all 16 commits (14 code and test commits and 2
UPSTREAM-DELTA docs commits; the old pin `d94f4ee7` was the 15th) applied with no conflict. One new commit follows.

| on rebase/v0.18.3-cat | on this branch | |
|---|---|---|
| bda0592b fix(memory): one-byte offsets for Int8 arrays | 17195037 | kept |
| f1b3b9f5 fix(cohere): scope FFT input pointer to array lifetime | 55a441c1 | kept |
| 2ab5a423 test(packaging): bundle and parse the medical ARPA fixture | f69f492e | kept |
| 4d803fa3 build: select modern LP64 Accelerate declarations | 579ef148 | kept |
| bdf558af fix(tts): handle Int8 enum cases explicitly | 13490fad | kept |
| 658ee5c9 feat: expose currentDetectedLanguage() | 9362d356 | kept |
| 68ea9315 test: currentDetectedLanguage follows latest | 4b13432b | kept |
| 67d08cfb feat(asr): early model-native language via lang-tag logit peek | 6afcf8d7 | kept |
| 4916c255 feat(asr): expected-languages allowlist | 57bd8ac7 | kept |
| 109afb2e fix(asr): early soft language on the smart-speculative path | 46aee10a | kept |
| 07b038bf feat(download): completedBytes/totalBytes on DownloadProgress | f2f667a2 | kept (upstream still has none) |
| 336fcb5b fix(asr): open auto-detect no longer tags Spanish as Slovenian | 0eeaad0b | kept |
| 6bda79f0 fix: preserve live language and concurrent byte progress | ec6d3cb6 | kept |
| a37a449c style(tests): format bundled ARPA regression | b4e52133 | kept |
| d94f4ee7, 03156fb8 docs: UPSTREAM-DELTA | 2b847f99, 242d4856 | kept, superseded by this file |
| new | 40781fff fix(download): scaled two-step progress keeps completedBytes/totalBytes | **new** |

**40781fff** closes the "CtcModels byte gap" noted below. v0.18.4's Nemotron `downloadVariant` now runs two
downloads in a row (the variant, then `encoder_v2.mlmodelc`) through `CtcModels.scaledProgressHandler`, which rebuilt
each `DownloadProgress` from fraction and phase only. The Cat's model fetcher reads bytes, not the fraction, so a fresh
download would have shown 0 MB for its whole ~565 MB encoder step. The bytes now pass through as the current step's
own (per step, not summed: the second step's total is not known when the first starts). Test:
`CtcModelsDownloadProgressTests.testScaledHandlerKeepsTheStepsByteCounts`.

## What v0.18.3..v0.18.4 changes for the Cat

- **Kokoro fp32 Vocoder, opt-in** (810a0bd7 + e63b5230, #1135/#1138): `KokoroAneManager(vocoderPrecision: .float32)`
  loads `KokoroVocoder_v2.mlmodelc` (47 MB, fp32 compute) in place of the fp16 `KokoroVocoder.mlmodelc`. Upstream:
  the fp16 Vocoder on the Core ML CPU path of SME chips (A19 Pro, A20, M5) renders the first ~1 s of long utterances
  whispery; fp32 fixes it at ~2.8x the Vocoder time on an iPhone 17 Pro Max. The default stays fp16 and
  `requiredModels` still lists the fp16 bundle, so existing Kokoro caches keep working; asking for fp32 makes
  `ensureModels` fetch the 47 MB bundle. Legacy runtime only (`.v3` rejects fp32). The Cat's LocalAIKokoroTTS turns
  it on for SME chips when the bundle is on disk (it never downloads), with an A/B on the M5.
- **Nemotron multilingual `encoder_v2.mlmodelc`** (a36629c2, #1145): for the 560, 1120 and 2240 ms tiers,
  `downloadVariant` skips the tier folder's `encoder.mlmodelc` and fetches `encoder_v2.mlmodelc` (same weights and
  outputs, ~565 MB) so M2/M3 Neural Engines compile it; `preloadShared(from:)` loads whichever is there. A tier cached
  by an earlier release fetches it once (~565 MB) **whenever `downloadVariant` is called again**. For the Cat:
  `FluidAudioStreamingEngine.isModelDownloaded` required `encoder.mlmodelc`, which a fresh v0.18.4 download no longer
  has, so the Cat now accepts either encoder. The Cat calls `downloadVariant` only from its model download flow
  (Settings and Translate's model rows, through the app's model fetcher), and only for a tier that is not on disk, so
  an existing cache never re-downloads silently; M2/M3 Macs with an old cache keep the CPU-fallback encoder until the
  tier is deleted and downloaded again.
- **English Nemotron `encoder_int8_v2`** (b0ca295a, #1171): the Cat does not use `StreamingNemotronAsrManager`.
- **Opt-in split 2240 ms encoder** (653386fa): not adopted.
- **Downloads reject compiled bundles missing their program or weights** (fc74bdff, #1150): a damaged cached model is
  fetched again instead of crashing at load.
- **Offline diarizer drains Core ML outputs per embedSpans batch** (392ff8f6, #1148): the iOS memory growth fix.
- `transcribe(url)` and `transcribe(samples)` get the same samples (9c9f630b); pending tokens flush on an interior
  window that ends in a pause (e000dfde); EOU `rearm(keepTranscript:)` (a31f1515); Cohere ja/zh long-form cut at
  pauses (ba90110a); tdtJa seam copies dropped (eff40bde); vocabulary rescue floors on by default (66a239a3,
  5fff83ae); Pocket TTS keeps decimals in one chunk (22f0ffb1); Paradee 8M v1.3 (052df51a); NemoTextProcessing
  v0.3.4 (4ce08d26).
- **Release-build chunk trimming** (16780f04, #1160): a Swift 6.4 `-O` miscompile of unapplied
  `CharacterSet.<set>.contains` references, introduced by #1153 inside this same release range, so v0.18.3 never
  had it. Fixed before the tag.

No public API the Cat calls was removed or renamed. The only manifest change is the `NemoTextProcessing` binary
target (v0.3.1 → v0.3.4, new checksum); no new package dependencies, so the Cat's Package.resolved files change only
the FluidAudio revision.

## Tests (M5 Max, Xcode 27 toolchain, through the Cat's scripts/support/lac-build)

- `swift build`: complete in 44 s, 0 errors (38 dependency warnings, the same count as the v0.18.3 rebase).
- `swift test --parallel --num-workers 4`, run on 40781fff: XCTest 3357 run, 3356 passed, **1 failed**; Swift
  Testing 66 tests in 5 suites passed.
- The one failure is upstream's, not ours: `KokoroAneEnglishPhonemesTests.testEnglishPhonemesOnTheMandarinVariant`
  expects `θˈɜɹɾi` for "7:30" and gets `θˈɜɹTi` (Misaki's raw flap token `T`, not mapped to `ɾ`). It fails the same
  way on a clean checkout of tag `v0.18.4` on this Mac (`swift test --filter KokoroAneEnglishPhonemesTests`, 2 run,
  1 failed). It runs only where the Mandarin bundle `ANE-zh` and the English G2P are cached, so upstream CI probably
  skips it. It is the Mandarin variant's English frontend, which the Cat does not call (the Cat speaks
  `KokoroAneVariant.english`).
- The suite downloaded `campplus` (28 MB) and `sortformer/v3/fp16/SortformerNvidiaHigh_v2.1.mlmodelc` (243 MB) into
  the shared Application Support cache. Neither is used by the Cat, and both were removed after the run.

---

# Previous: rebase/v0.18.3-cat

Branch `rebase/v0.18.3-cat` = upstream `FluidInference/FluidAudio` tag `v0.18.3` (commit `c8b41f98ea`, 246 commits and
13 releases after v0.15.5) plus the Cat's fork commits. It replaces the Cat's pin
`d116b79fb5a9386a9eac67ecbc76230d2e524fc1` (v0.15.5 + 8 commits, branch `fix/open-mode-language-prior`).
Written 2026-11-17 by w-fluidaudio (Claude Opus, M4) from brief
`scratch/2026-11-16/transcription-translation-codex-briefs/fluidaudio-0183-rebase.md`.

## How it was built

Not a fresh replay of the 8 commits: the October qualified rebase `codex/rebase-qualified-20261021` (v0.17.7 + 38,
then our series with its conflicts already resolved and reviewed) was cherry-picked onto `v0.18.3` with `-x`. All 14
commits applied without a conflict; each commit message names its source sha.

## Our commits

| d116b79 series (v0.15.5) | on this branch | |
|---|---|---|
| 4f9eee09 currentDetectedLanguage() | 658ee5c9 | kept |
| ca6eb46e test: currentDetectedLanguage | 68ea9315 | kept |
| 92a228f9 early language via lang-tag logit peek | 67d08cfb | kept |
| 53557ffe expected-languages allowlist | 4916c255 | kept |
| db5cf62c early soft language on smart-speculative path | 109afb2e | kept |
| ac59e8be completedBytes/totalBytes on DownloadProgress | 07b038bf | kept (upstream DownloadProgress still has only fractionCompleted + phase) |
| d116b79f open auto-detect: Spanish not Slovenian | 336fcb5b | kept |
| 1911536b resolve compiler warnings | — | **dropped**, see below |

Added from the October qualification (not in d116b79, none upstream in v0.18.3; `git cherry v0.18.3` lists each `+`):

- bda0592b fix(memory): one-byte offsets for Int8 arrays
- f1b3b9f5 fix(cohere): scope FFT input pointer to array lifetime
- 2ab5a423 / a37a449c test(packaging): bundle and parse the medical ARPA fixture (+ format)
- 4d803fa3 build: select modern LP64 Accelerate declarations
- bdf558af fix(tts): handle Int8 enum cases explicitly
- 6bda79f0 fix: preserve live language and concurrent byte progress (follow-up to our language + bytes commits)

**Dropped 1911536b** (warnings-only, no behaviour). The October rebase replaced it with the focused fixes above.
Re-applied to v0.18.3 it conflicts in 6 files that upstream rewrote (Package.swift, OfflineEmbeddingExtractor batch
embedding, AudioConverter, StyleTTS2/Supertonic3 MultiArray, DiarizationBenchmarkUtils). The fork still builds with
38 warnings under `swift build`; the Cat consumes FluidAudio as a remote package, where SwiftPM suppresses dependency
warnings, and the Cat's LocalSpeechKit build reports 0 warnings. A fresh warnings commit can follow if wanted.

## What v0.15.5..v0.18.3 changes for the Cat

The Cat's call sites (LocalSpeechKit, speech-bench) compile against this branch with **no source change**: no public
API the Cat uses was removed or renamed. Behaviour changes on paths the Cat calls:

- **Offline diarizer keeps overlapping speech by default** (d28bde8d, #1081): `OfflineDiarizerConfig.default`
  now has `exclusiveSegments = false`. The Cat attributes each word to one speaker, so its pin branch sets
  `exclusiveSegments = true` explicitly (behaviour unchanged, with a test).
- **Offline diarizer clustering threshold changed meaning** (df1417ce, #802; first bad commit by `git bisect`
  over v0.15.5..v0.18.3): the threshold is now the dendrogram cut itself, where 0.15.5 cut at
  `sqrt(2 - 2 * threshold)`. With the default 0.6 applied directly, the Cat's committed AMI clip
  (`ami-es2004a-multispeaker-16k.wav`, 75 s, 2 speakers) diarizes as ONE speaker (`fluidaudiocli process --mode
  offline`: d116b79 7 segments / 2 speakers, v0.18.3 6 / 1). With the cut set to `sqrt(2 - 2 * 0.6)` v0.18.3 gives
  the same 7 segments and 2 speakers as d116b79, segment for segment. The Cat's pin branch sets that cut (red test
  first). Adopting upstream's pyannote-parity default needs the speech-bench comparison.
- Offline diarizer: speaker caps (3ebb2859), silent frames excluded from the
  FBank mean (3e5a323b), short spans tiled (a5f70903), cancellation propagated (ce9f85e5), batched embeddings.
- Sortformer: streaming mel no longer emits phantom frames that drifted timestamps late (baa11f65); complete audio
  gets a prediction for every frame (41c53ce4).
- Nemotron multilingual streaming (the Cat's live engine): all-blank pause spans rescued (2ef3a0bc), partial
  callback publishes only rescue-settled text (038b50f9) and skips unchanged partials (e90e84f8), cancelled
  recognition waits to exit (6924debc), decode-time vocabulary biasing available (0dc46a3c), raw encoder-output
  callback (9a404d63).
- Parakeet TDT sliding window: seam repairs (b20d2098, f59050ed, 30379135), dropped opening speech recovered
  (8ff96513), monotonic stable prefix for token revisions (4d1b57bc).
- Downloads: resume instead of purge (96b25669), transient network errors keep the cache (19a1c9d6), stall
  watchdog (64760ba2), pinned immutable revisions for diarization artifacts (a6f1ca89) with legacy cache adoption
  (04e363c2).

New and available, not adopted by this move (later work per the speech research): SenseVoice fixes and confidences,
Parakeet Ultra / Nemotron Unified, Cohere Transcribe v3 decoder, Canary speech translation, Nemotron 3.5
Transcribe Lite, LS-EEND / Nemotron-3 diarization, Kokoro ANE / Pocket TTS / Phonon / Paradee voices, FSMN-VAD.

## Packaging changes to know

- New platforms in the manifest: visionOS 2, tvOS 17 (no effect on the Cat).
- **New prebuilt binary target `NemoTextProcessing`** (Rust text normalization, xcframework from
  `FluidInference/text-processing-rs` v0.3.1, checksum-pinned) and a `LuxTtsG2pResources` target. Both are linked by
  default. `Package@swift-6.2.swift` makes them opt-out traits (`NemoTextProcessing`, `TTS`, `Diarizer`). The Cat
  uses ASR + VAD + diarization only, so `traits: ["Diarizer"]` would keep the ~18 MB engine and the TTS code out of
  the app. Not done in the pin branch: every Cat package is `swift-tools-version: 6.0` (traits on a dependency need
  6.1+), and `scripts/ci/package-graph.py` re-emits remote dependencies without traits. Follow-up decision.

## Tests (M4, Xcode 27.2.1 toolchain, through scripts/support/lac-build)

- `swift build`: complete, 0 errors (38 dependency warnings, see above).
- `swift test --skip SpeakerEnrollmentTests` (upstream CI's split): XCTest 3249 executed, 119 skipped, 0 failures;
  Swift Testing 66 tests in 5 suites passed.
- `swift test --filter SpeakerEnrollmentTests`: 21 executed, 0 failures.
- Note: upstream's suite downloads models on first run (parakeet-ja, campplus, a Sortformer high-latency bundle,
  LS-EEND ami, online pyannote/wespeaker). They were removed from the shared cache after the run except the small
  online diarization files inside `speaker-diarization`.
- Known gap (Codex review): `CtcModels.scaledProgressHandler` (new upstream, custom-vocabulary word spotting)
  rebuilds `DownloadProgress` from fraction and phase only, so `completedBytes`/`totalBytes` are nil on that path.
  The Cat does not call `CtcModels`; ModelHub's ProgressReporter path carries the bytes.
- The Cat pins `d94f4ee7` (code identical to this commit's parent chain); later commits on this branch are docs.
