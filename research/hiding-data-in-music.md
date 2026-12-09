# Hiding a two-player game's network data in its music: speaker → room → mic at 3 m, in real time

Research note, 2026-12-02. Question: can the game's lockstep input stream ride inside the game's own music,
instead of an obvious modem screech, between two PCs about 10 ft (3 m) apart in a room with people?
Bracketed numbers such as [D1] point to the references at the end. Text marked **(estimate)** is my own
calculation or judgement, not a published result.

## Verdict

1. **Yes, but only in a fairly quiet room, and only if the game's music is written to carry the data.** Classic
   watermarking, which hides bits under music the receiver doesn't know, tops out at about 0.04–0.8 kbit/s Shannon
   limit at 10 ft on this PC's measured channel **(estimate, §3)**. Published over-the-air systems reach
   0.1–1 kbit/s at 1–3 m [D1][E1][E2][O1], and their messages take about 1.5–30 s to arrive (a Dolphin packet is
   ≈ 3.6 s). That is too slow and too fragile for 20 Hz lockstep.
2. **The design to try is a "data percussion" layer.** The game's cymbal, hi-hat, shaker or guitar-fizz layer in
   4–12 kHz is literally made of OFDM symbols on a 50 ms rhythm grid. The bits ride in the phases; the loudness
   follows the music. Estimated usable rate, quiet room: 0.05–0.7 kbit/s per player with music at −20 dB, and
   0.4–3.5 kbit/s per player at −10 dB **(estimate, §3.3)**. Levels are relative to a full-scale sine at the
   speaker volume used for the measurements. At the louder level, a 4–8-byte packet every 50–100 ms fits.
3. **Latency is about 85–135 ms one way (estimate, §5).** That is one 50 ms symbol plus about 10 ms audio buffers
   each way [W1] and 9 ms of flight, which fits a 150–200 ms lockstep budget.
4. **Listeners hear a bright percussion texture, not a modem.** Listening tests of similar masked or
   band-replaced OFDM were near chance with 40–50 people [E1][E2]. However, this exact "data as an instrument"
   design is untested and needs an ABX check (listeners judge which of two clips a third one matches).
5. **With people talking (the measured 0.2 kbit/s case), hidden data falls to about 0.1 kbit/s or less
   (estimate).** The game needs a fallback: a lower tick rate, a louder data layer, or an obvious chirp link.

## What the game needs

- **Doom's input packet:** 8 bytes (`ticcmd_t`: forwardmove, sidemove, angleturn, consistancy, chatchar,
  buttons) [G1] at 35 tics/s (`TICRATE 35`) [G2]. That is 2.24 kbit/s per player before headers. Doom also
  resends missed tics: it keeps `BACKUPTICS 12` and uses an `NCMD_RETRANSMIT` request [G3].
- **Compact input assumed here:** 2 bytes of input, plus 1 byte of sequence/flags and 1 byte of CRC, gives
  32 bits per tic. That is 640 bit/s at 20 Hz, or 320 bit/s at 10 Hz with two tics per packet **(estimate)**.
- **Channel measured on this PC** (Shannon limits for the whole link at 10 ft; sending power relative to a
  full-scale sine; range = noisy to quiet room) [M]:

  | Band | −20 dB | −10 dB |
  |---|---|---|
  | Audible, 20 Hz–20 kHz | 0.2–6.8 kbit/s | 1.4–24 kbit/s |
  | 18–20 kHz only | 0.08 kbit/s | — |

  Other measurements [M]: room noise per Hz falls about 45 dB from 1 kHz to 19 kHz, the speakers are strongest
  from 250 Hz to 12 kHz, RT60 is about 0.3 s, and the two PCs' clocks differ by up to about 100–200 ppm.
- **Audio Lab's own secret chat** (18–20 kHz chirps) carries 143 bit/s of text in fast mode, summed over every
  lane [R1][R2]. That is too slow and is not music.

## 1–2. What exists: techniques and systems compared

"Over the air" means the sound left a loudspeaker and was recorded by a microphone in a room. "Shannon" values
are theoretical limits. Every other number comes from the source in that row.

| Technique / system | Source (title, venue, year, URL) | Method | Bit rate | Distance | Errors | Audibility | Frame / latency | Real-time? |
|---|---|---|---|---|---|---|---|---|
| Spread spectrum watermark (principle) | Cox, Kilian, Leighton, Shamoon, "Secure spread spectrum watermarking for multimedia", IEEE Trans. Image Processing, 1997, https://doi.org/10.1109/83.650120 | i.i.d. Gaussian watermark added to perceptually significant components [C1] | Over air, about 10 bit/s; "the signal cannot be extracted unless the spreading factor … is made high" [D1] | — | — | Hidden under a masking threshold [D1] | Seconds (about 1 character/s for watermarking in general) [D1] | Yes, but slow |
| Spread spectrum in music, over air | Lazic & Aarabi, "Communication over an acoustic channel using data hiding techniques", IEEE Trans. Multimedia, 2006, https://doi.org/10.1109/TMM.2006.879880 (+ thesis, U. Toronto 2005, https://utoronto.scholaris.ca/bitstreams/051810f2-5038-494f-96a7-1619d190caa8/download) | Frequency-domain SS shaped by the previous frame's psychoacoustics; 2048-sample codewords [L1] | Abstract: "213 bits/s, … error rate under 10%" [L0]. The thesis's own table: 213 bits/**minute** (3.55 bit/s) at 9.49 %, 64 bits/min (1.07 bit/s) at 1.87 % [L1] | 1 m (rates); "reasonably well" at 5 m [L1] | 1.9–9.5 % uncoded [L1] | Data-to-host ratio −10 to 0 dB [L1] | 4096-sample frames [L1] | Encoder can run live |
| Spread spectrum, ACR-style detector | Tai & Mansour (Amazon), "Audio watermarking over the air with modulated self-correlation", ICASSP 2019, https://arxiv.org/abs/1903.08238 | SS in DCT blocks; blind self-correlation of adjacent blocks cancels the room [T1] | Presence detection (≈1 bit per watermark) [T1] | Room, 12 conditions [T1] | ROC "almost perfect" when watermark ≥ 0.8 s; tolerates ≤ 300 ppm drift at 1 s [T1] | 10 expert listeners: indistinguishable [T1] | ≥ 0.8 s per watermark [T1] | Yes (Python demo) [T1] |
| Sonic watermarking (live music mixed in air) | Tachibana, "Sonic watermarking", EURASIP J. Applied Signal Processing, 2004, https://doi.org/10.1155/S1110865704403138 | Raises host magnitude in pseudorandom time-frequency tiles [S1] | 64-bit message per 30 s; 128 bits/min at 4 % error (popular music) [L1] | Auditorium recording [S1] | Message detection 96 % pop, 99 % orchestral, 60 % solo [L1] | MUSHRA "excellent" [S1] | 30 s per message [L1] | Embedding yes [S1] |
| Echo hiding | Gruhl, Lu, Bender, "Echo hiding", Information Hiding 1996, https://doi.org/10.1007/3-540-61996-8_48 | Bits = short echoes (delays about 100–150 samples at 44.1 kHz) [L1] | — | **Inapplicable over air:** room echoes and speaker ringing swamp it [D1] | — | Short echoes not perceived [D1] | — | — |
| Echo-like broadcast watermark (VP1) | ATSC A/334 "Audio Watermark Emission" (Verance VP1), 2016/2026 rev., https://www.atsc.org/atsc-documents/a3342016-audio-watermark-emission/ | Sign of an autocorrelation difference at τ = 3 ms in 2.5–5 kHz [A1] | 106 symbols/s; 159-bit cell (32 header + 127 packet) per 1.5 s [A1] | Specified for decoded PCM, not air [A1] | Errors allowed; ECC built in [A1] | Strength ≈ 0.3 recommended [A1] | 1.5 s per packet [A1] | Yes (broadcast) |
| Phase coding / MCLT phase | Cho, Choi, Kim, "An acoustic data transmission system based on audio data hiding", EURASIP JASMP, 2015, https://doi.org/10.1186/s13636-015-0053-x (builds on Yun et al., IEEE SPL 2010, https://doi.org/10.1109/LSP.2009.2032751) | Data in MCLT coefficient phases, 6.5–9.2 kHz, 4× repetition, segmental-SNR adjustment [K1] | 231 bit/s [K1] | 1, 3, 5, 7 m; 11×7×3 m room, RT60 1.1 s; music 65 dB SPL at 1 m vs 40 dB noise [K1] | Longer frames lower BER at 5–7 m; rate-1/3 convolutional code helps [K1] | Mean PEAQ ODG −0.31 (512-sample frame) to −1.16 (8192) [K1] | MCLT 512–8192 samples (12–186 ms) [K1] | — |
| SoundSticker (phase OFDM) | Chen et al., "The design and implementation of a steganographic communication system over in-band acoustical channels", ACM Trans. Sensor Networks, 2023, https://doi.org/10.1145/3587162 ; samples https://soundsticker.github.io/ | Phase-modulated OFDM in audible sound; real-time preamble detection; rate adaptation [SS1] | Goodput 257–381 bit/s on the authors' samples (instrumental 298, vocal 340–381, speech 258–265) [SS2] | Paper not accessible here | — | "Excellent sound quality"; survives MP3/AAC [SS1] | — | Smartphones and ESP32 [SS1] |
| Patchwork | Bender, Gruhl, Morimoto, Lu, "Techniques for data hiding", IBM Systems Journal, 1996, https://doi.org/10.1147/sj.353.0313 | Raise one band and lower another (statistical bias) [D1] | About 40 bit/s over air; "anything higher can significantly degrade sound quality" [D1] | — | — | — | — | — |
| QIM / dither modulation | Chen & Wornell, "Quantization index modulation…", IEEE Trans. Inf. Theory, 2001, https://doi.org/10.1109/18.923725 ; Costa, "Writing on dirty paper", IEEE Trans. Inf. Theory, 1983, https://doi.org/10.1109/TIT.1983.1056659 | Quantize the host to one of several lattices [Q1] | Theory: a host known to the encoder costs no capacity [Q2] | Not tested over air in sources found | Plain dither modulation is "largely vulnerable to amplitude scalings" [Q3] | — | — | — (a room's gain and filtering scale every coefficient, so plain QIM is unsuited **(estimate)**) |
| Acoustic OFDM (NTT DoCoMo) | Matsuoka, Nakashima, Yoshimura, "Acoustic communication system using mobile terminal microphones", NTT DoCoMo Tech. J. 8(2), 2006, https://www.docomo.ne.jp/english/binary/pdf/corporate/technology/rd/technical_journal/bn/vol8_2/vol8_2_004en.pdf ; Matsuoka et al., "Acoustic OFDM: embedding high bit-rate data in audio", MMM 2008, https://doi.org/10.1007/978-3-540-77409-9_47 ; Nakashima et al., "Evaluation and demonstration of acoustic OFDM", Asilomar 2006, https://doi.org/10.1109/ACSSC.2006.355061 | Music above 5 kHz is low-passed out; the 5–10 kHz band is refilled with OFDM whose subcarrier powers follow the music's spectral envelope; sync is PN spread under the masking threshold [D1] | Test system: 234 subcarriers at 21.5 Hz, BPSK/QPSK, 0.63/1.25 bit/s/Hz before coding [D1]. 0.9 kbit/s at BER < 0.1 to 4 m, ±30° [D2]. "Several hundred bps" [D3] | QPSK to 3 m, BPSK to 4 m at BER ≈ 5 %, 70 dB SPL [D1]; about 3 m [D3] | BER ≈ 5 % at 3–4 m, corrected by BCH [D1] | Subjective tests in [D3] (not read) | Prototype: frame 2032 samples (46 ms), guard 600 (14 ms); 72-byte text at > 90 % within 1 m after about 1.5 s of sound [D1] | Yes (handset prototype) [D1] |
| Dolphin | Wang, Ren, Zhou, Lei, Koutsonikolas, Su, "Messages behind the sound: real-time hidden acoustic signal capture with smartphones", MobiCom 2016, https://doi.org/10.1145/2973750.2973765 (journal: IEEE TMC 2019, https://doi.org/10.1109/TMC.2018.2842771) | OFDM in 8–20 kHz: on-off keying 14–19.9 kHz (music above 14 kHz cut) or energy-difference keying 8–14 kHz; strength follows the music's energy [O1] | About 500 bit/s raw at 1 m (> 95 % decoded) [O1] | Up to 8 m at 80 dB (> 80 % uncoded) [O1] | Goodput with FEC: 261 / 209 / **157** / 105 / 52 bit/s at 0–1 / 1–2 / **2–3** / 3–4 / 4–6 m [O1]; > 90 % decoded in an office, a restaurant and a square [O1] | 40 listeners: scores about 4 ("almost unnoticeable") at β = 0.5 [O1] | 100 ms symbols + 10 ms CP; packet = 100 ms chirp + 50 ms silence + 31 symbols [O1] (≈ 3.6 s **(estimate)**); preamble detection takes 369–543 ms [O1] | Yes: 25–37 ms decode per symbol on phones [O1] |
| Data hidden in music (ETH) | Eichelberger, Tanner, Voirol, Wattenhofer, "Receiving data hidden in music", HotMobile 2019, https://doi.org/10.1145/3301293.3302360 (PDF https://tik-db.ee.ethz.ch/file/a1fda73960fd7bae720c35f9aae0afef/) | DBPSK OFDM subcarriers placed beside the music's own harmonics (500 Hz–8 kHz); the 8–10 kHz band is replaced by OFDM at the music's amplitude [E1] | 922–984 bit/s [E1] | 2 m at 63 dB; 24 m hallway at < 5 % BER; 15 m auditorium at ≈ 10 % [E1] | 1.5–14 % uncoded; classical music worst [E1] | 50 participants: 32 % wrong in direct A/B ("slightly noticeable") [E1] | 200 ms symbols incl. 66.6 ms CP [E1] | Offline in the paper [E1] |
| Imperceptible audio communication (ETH) | Eichelberger, Tanner, Voirol, Wattenhofer, "Imperceptible audio communication", ICASSP 2019, PDF https://tik-db.ee.ethz.ch/file/8a61c16532c1d4f9021d3aaf06f4f381/ | As above with gentler settings; 9.8–10 kHz carries the subcarrier map [E2] | 309–412 bit/s [E2] | 2 m at 63 dB; up to 24 m [E2] | 2.2–4.2 % at 2 m [E2] | 40 participants: blind test at chance (Δp = −7.9 %), 40.6 % wrong in direct A/B [E2] | 200 ms symbols, 66.6 ms CP [E2] | — |
| Chirp aerial modem (not hidden) | Lee, Kim, Choi, Choi, "Chirp signal-based aerial acoustic communication for smart devices", INFOCOM 2015, https://doi.org/10.1109/INFOCOM.2015.7218629 | Inaudible chirps [H1] | 16 bit/s [H1] | Up to 25 m indoors [H1] | — | Inaudible [H1] | — | — |
| ggwave (not hidden) | ggwave README, https://github.com/ggerganov/ggwave | Multi-frequency FSK: 6 tones, 96 bins, 46.875 Hz spacing, from 1875 Hz (audible) or 15 kHz [GW] | 8–16 bytes/s (64–128 bit/s) [GW] | — | Uses ECC [GW] | Obvious tones | Start/end markers [GW] | Yes |
| Quiet (not hidden) | Quiet README + profiles, https://github.com/quiet/quiet | OFDM/GMSK via liquid-dsp; e.g. `audible-7k-channel-0`: OFDM, 48 subcarriers at 9.2 kHz, v29 + RS8 [QU] | The profile names state about 7 kbit/s audible and 3.6 kbit/s near-ultrasonic (`ultrasonic-3600`) [QU] | — | — | Audible profiles are plainly audible; the README warns that the `cable-` profiles "should not be used on channels that could be heard by people" [QU] | — | Yes |

**Commercial watermarks** (Cinavia, Nielsen, Digimarc, Intrasonics, Cifrasoft): no public primary specification
was retrieved in this session, so none of their numbers are used here. The only standardized one found is
Verance's VP1 (ATSC A/334) above [A1].

What the table says:
- **Hiding under unknown music costs rate.** The host music is noise to a blind decoder [L1][T1].
- **Echo- and QIM-type methods break in rooms.** Room echoes and the room's gain and filtering defeat them
  [D1][Q3].
- **The fast systems all use OFDM.** They are also the ones that cut a band out of the music, or sit right beside
  strong music components [D1][O1][E1].
- **Under arbitrary music, about 1 kbit/s at 2 m is the published ceiling,** and only for busy, loud music [E1].
  ETH found that a classical piece with a wide dynamic range was the hardest [E1].

## 3. How much data fits under the music, and the signal-to-noise budget at 3 m

### 3.1 Masking: how loud the data may be

- **Close in frequency.** A strong component masks weaker sound within its critical band, about 0.2·f wide above
  500 Hz [E1][E2].
- **Noise-like maskers.** The standard quality meter PEAQ (ITU-R BS.1387) puts the masking threshold 3 dB below
  the spread excitation up to about 2 kHz, rising as 0.25 dB per Bark above that (about 4–6 dB at high
  frequencies) [P1]. Noise is therefore only just hidden when it sits about 3–6 dB under a noise-like masker.
- **Tonal maskers.** Tones mask noise much less. Perceptual-coding reviews quote a threshold about (14.5 + Bark)
  dB below a tonal masker [P2]. That value is as commonly quoted; I did not re-read it in [P2] this session.
- **Masking works in practice.** Perceptual coders put their quantization noise under these thresholds and reach
  transparency at 128 kbit/s [P3].
- **Masking in time.** Sound is masked about 5–20 ms before and 50–200 ms after a loud event [D1]. PEAQ models
  forward masking with 4–20 ms time constants [P1]. ETH concluded that temporal masking "can hardly be exploited"
  [E2].
- **Bands can be swapped outright.** Music in 5–10 kHz can be replaced by OFDM subcarriers of the same amplitude
  "without a severe degradation in sound quality" [E1, citing D1]. Perceptual audio coding uses the same idea:
  MPEG-4 AAC's Perceptual Noise Substitution codes noise-like bands parametrically [P4].

**Design margins used below (estimate):** data 10–15 dB under the music in each band when it hides under music
it doesn't own (mixed tonal and noise maskers), and 0 dB when the data replaces a noise-like part of the music.

### 3.2 The receiver's real problem is the music, not the room

A blind receiver hears the masking music as noise. Data hidden 15 dB under the music therefore has an SNR of
−15 dB or worse at any distance. Lazic computed 448 bit/s for −15 dB over 20 Hz–10 kHz [L1].

Two ways out:
- **Informed decoding.** In lockstep both PCs run the same simulation, so the receiver can synthesize the
  sender's music itself and subtract it after estimating the room. The cancellation depth is limited by how well
  the room response is tracked; 20 dB is assumed below **(estimate)**.
- **Don't put music under the data.** Either refill a band whose music was removed (Acoustic OFDM [D1]; ETH's
  upper band [E1]), or let the data be that part of the music. Dirty-paper coding [Q2] says a host known to the
  encoder costs no capacity in theory, and a composer-controlled band realizes that directly.

### 3.3 Estimate on this PC's channel (10 ft)

**Method (estimate).**
- **Channel model:** gain G(f) and noise N(f) come from `scratch/shannon.py` [R2]: the Room-map calibration IRs,
  plus a quiet recording or the Room monitor's normals.
- **Fitted to the 10-ft figures [M]:**
  - An extra loss (0.7–10.8 dB across the four G/N variants) makes the flat −20 dB whole-band limit equal 6.8
    kbit/s. The fitted model then gives 28–31 kbit/s at −10 dB against the measured 24, so it is about 20–30 %
    optimistic.
  - A "noisy room" is a uniform noise rise (+16.4–17 dB) fitted to 0.2 kbit/s at −20 dB. It gives 1.8–1.9 kbit/s
    at −10 dB against the measured 1.4.
- **Music spectrum (assumption):** flat 60–250 Hz, −3 dB/octave to 2 kHz, −6 dB/octave above. With this shape,
  4–12 kHz holds 10.5 dB less power than the whole mix, and 2–12 kHz holds 6.5 dB less.
- **Music level:** the total power relative to a full-scale sine, at the speaker volume used for the
  measurements. Turning the speaker up by 10 dB moves every row up one column, if the speaker stays linear.

**Shannon limits, kbit/s (ranges over the four G/N variants, both players' share together; estimate):**

| Scenario (quiet room) | music −30 dB | music −20 dB | music −10 dB |
|---|---|---|---|
| Blind watermark, data 10 dB under music | 0.01–0.04 | 0.12–0.23 | 0.74–0.82 |
| Blind watermark, data 15 dB under music | ≤ 0.01 | 0.04–0.07 | 0.24–0.26 |
| Informed (known music cancelled by 20 dB), data 10 dB under | 0.01–0.05 | 0.14–0.45 | 1.30–2.92 |
| Data **is** the 4–12 kHz layer, at the music's own level | 0.04–0.08 | 0.39–0.75 | 3.20–5.64 |
| Data is the 2–12 kHz layer | 0.06–0.12 | 0.62–1.13 | 4.78–8.11 |
| Data is the 4–12 kHz layer, mixed 6 dB brighter | — | 1.44–2.63 | 8.97–13.85 |

| Scenario (noisy room, the 0.2 kbit/s case) | music −20 dB | music −10 dB |
|---|---|---|
| Blind, 10 dB under | ≤ 0.01 | 0.03–0.08 |
| Data is the 2–12 kHz layer | 0.01–0.03 | 0.13–0.27 |
| Speech-shaped noise instead of uniform, 4–12 kHz layer mixed 6 dB brighter | 0.01–0.02 | 0.12–0.22 |

**Turning these limits into usable rates (estimate):**
- A real modem with pilots, a cyclic prefix and FEC reaches about 25–50 % of the Shannon limit.
- Two players sharing 4–12 kHz each get half of it.
- Music at −20 dB with a bright data layer gives 0.18–0.66 kbit/s per player: 2–8 bytes every 100 ms.
- Music at −10 dB gives 0.4–1.4 kbit/s per player with a normal mix, or 1.1–3.5 kbit/s with a bright one:
  2.5–22 bytes every 50 ms.

The compact 32-bit tic therefore needs the louder setting at 20 Hz, or 10 Hz ticks at −20 dB. A classic blind
watermark misses both.

## 4. We control the music: designs and prior work

**Prior work found.**
- **Acoustic OFDM** adds tones at frame boundaries under temporal masking. The authors note that "it is possible
  to create a melody here by selecting appropriate tone-signal frequencies" [D1].
- **ETH** suggests raising rates "by adapting the music, for instance by amplifying maskers" [E1], and modifying
  "the spectrum of a song … to allow higher amplitudes of the data carriers" [E2].
- **Music generated from the bits** exists, reportedly at lower rates [E1 on X1]. Earlier MIT work studied unobtrusive
  device sounds [X2].
- **Nothing found on game music composed as a real-time netcode carrier** (with web search engines blocked,
  only OpenAlex, publishers and author pages were searched).

**Options, best first (estimate).**
1. **Data percussion / texture layer (recommended).**
   - Hi-hats, shakers, ride/crash wash, guitar fizz, rain or industrial hiss in about 4–12 kHz are generated as
     OFDM symbols. Subcarrier magnitudes follow the instrument's designed spectrum and the bits ride in the
     phases, as in ETH's scheme [E1][E2].
   - This is the band where room noise is low and falling [M], the speakers are still strong [M], and speech
     noise is weak (above 8 kHz in Dolphin's café and square recordings [O1]).
   - There is no host interference, because nothing else plays there.
   - Rhythm on a fixed 50 ms grid (32nd notes at 150 BPM) keeps every accent or decay change at a symbol boundary
     or inside the cyclic prefix. A drop inside a symbol would smear energy between subcarriers.
   - The layer must never fall silent, since a quiet passage carries nothing.
2. **Reserved holes under loud parts.** Notch the tonal parts where data goes, as ETH and DoCoMo filter the music
   [E1][D1]. This is easy when the synth renders stems separately.
3. **Informed cancellation of the other player's known tonal stems.** The receiver synthesizes them from the
   shared game state, which helps the lower bands (§3.3 row 3).
4. **Data-carrying notes or timbre.** Pick melody notes or chords from the bits. Even generous estimates (8
   pitches = 3 bits per note, 8 notes/s, 4 voices) give about 0.1 kbit/s, and the music sounds random
   **(estimate)**. Keep this for the start-of-game sync jingle or a heartbeat.
5. **Music plus OFDM shaped to a masking curve.** This is Dolphin/ETH-style hiding under the tonal parts: the
   blind rows of §3.3. Use it only as extra capacity on top of option 1.

## 5. Latency: who can deliver 4–16 bytes every 50–100 ms?

- **Watermark detectors integrate for 0.8 s to tens of seconds:** at least 0.8 s [T1], 1.5 s per VP1 packet [A1],
  30 s per sonic-watermark message [L1], about 1.5 s for an Acoustic OFDM text [D1].
- **Dolphin decodes each symbol in 25–37 ms,** but a packet is about 3.6 s long and finding its preamble takes
  0.37–0.54 s [O1].
- **OFDM itself is fine.** Symbols of 46–200 ms are what the published systems use [D1][O1][E1]. A lockstep game
  can skip per-packet preambles altogether: both sides keep the shared symbol clock after an initial sync and
  track drift from pilots.
- **Budget for a 50 ms symbol (estimate):**

  | Step | Time |
  |---|---|
  | One symbol (40 ms + 10 ms CP) | 50 ms |
  | Render buffer | ~10 ms (Windows default) [W1] |
  | Capture buffer | ~10 ms [W1] |
  | Flight over 3 m | 9 ms |
  | Decode | ~5 ms |
  | **One way** | **≈ 85 ms** |

  Add up to 50 ms waiting for the next symbol slot, so at most ≈ 135 ms. Lockstep input delay would be 2–3 tics
  at 20 Hz.
- **Room echoes (estimate):** with RT60 0.3 s, reverberant energy decays with a time constant of about 22 ms. A
  10 ms CP leaves about a third of the reverberant energy as inter-symbol interference for 40 ms symbols. That is
  a floor of roughly +1 to +5 dB SIR at 3 m, and it matters little at the ≤ 0 dB per-subcarrier SNRs of hidden
  data. If BER floors appear, use a 15–20 ms CP, or 100 ms symbols carrying two tics.
- **Clocks (estimate):**
  - Frequency: 100–200 ppm is 1.2–2.4 Hz at 12 kHz, which is 5–10 % of a 25 Hz subcarrier spacing. The resulting
    crosstalk between subcarriers (about −15 to −21 dB) should be removed by resampling, as Acoustic OFDM does
    [D1]. Tracking pilots remove the timing drift.
  - Timing drifts 0.1–0.2 ms per second, so symbol timing must be tracked continuously.

## Recommended design

**Music.** A deterministic synth seeded by the lockstep state renders:
- tonal stems (bass, guitars, pads, lead) mostly below about 4 kHz;
- one data-texture stem per player in 4–12 kHz.

Make the two PCs a "duet": each speaker plays its own player's texture plus part of the arrangement, so the room
never hears identical copies.

**Physical layer (starting values to tune, not results):**

| Parameter | Value |
|---|---|
| Sample rate | 48 kHz |
| Symbol | 1920-sample IFFT (40 ms, 25 Hz spacing) + 480-sample cyclic prefix = 50 ms, one 20 Hz tic |
| Band split | Each player gets alternating ~500 Hz sub-blocks of 4–12 kHz, with 4-bin guards because the clocks are unsynchronised |
| Pilots | 2–4 per block, for timing and ppm tracking |
| Modulation | Differential BPSK in time (no channel estimate needed; robust to the amplitude envelope; ETH used DBPSK [E1]) |
| Amplitude | Follows the instrument's scripted spectrum and envelope; the data never sets loudness |

**Link layer.**
- One self-contained FEC codeword per symbol (rate 1/3–1/2, about 140 coded bits per player).
- Payload 4–8 bytes: input, sequence number and CRC-8/16.
- Every packet repeats the previous 1–2 tics' inputs, like Doom's backup tics [G3]. No acknowledgements are
  needed on a broadcast medium.

**Full duplex.**
- Each PC subtracts its own known output with an adaptive echo canceller and decodes only the other player's
  blocks.
- Optionally it also cancels the other player's known tonal stems.
- Separate bands are needed because the own speaker is about 10–15 dB louder at the mic **(estimate)** and echo
  cancellation is not deep enough to share one band.

**Sync.** A short audible start-of-game jingle, built on the existing chirp modem [R1], fixes the symbol clock
and clock offset. After that, timing and ppm are tracked from the pilots.

**Adaptation.** The receiver reports SNR in its own packets. If the margin drops (people talking, quiet music):
- the game raises the texture layer;
- or it switches to two-symbol (100 ms) packets, Doom-style ticdup;
- or, as a last resort, it falls back to an overt chirp link.

## What to prototype first

1. **Offline, nothing plays.**
   - Synthesize 30 s of music with the data-texture stem.
   - Convolve it with the measured Room-map IRs, scaled to 3 m, and add recorded quiet and talking-room noise,
     reusing `scratch/shannon.py`'s G/N [R2].
   - Decode in real-time-sized chunks.
   - Measure packet loss and latency at music −30/−20/−10 dB, and check the §3.3 estimate.
2. **Listening (the user).** ABX the same tune with a real hi-hat/shaker stem against the data stem, at game
   volume, offline files.
3. **One PC over the air.** Its own speaker into its own mic, short, at −30 dB first as AGENTS.md requires. Go
   louder only with the user's OK.
4. **Two PCs at 10 ft, one way, then full duplex** with own-signal cancellation and the band split.
5. **Only then wire it into the lockstep loop,** with redundant tics and SNR-driven rate fallback.

## Not verified / limits of this note

- Web search engines were blocked for most of the session. Sources were reached through OpenAlex, publisher
  pages, author pages and arXiv.
- Not read in full (abstract or citing text only): SoundSticker [SS1], Acoustic OFDM MMM 2008 [D3], Lee 2015
  [H1], Chen et al. 2009 [B2], Del Galdo et al. 2011 [B3], Kirovski & Malvar 2003 [C2], Gruhl et al. [EH],
  Bender et al. [BG], Painter & Spanias [P2], Madhavapeddy et al. [X1].
- Lazic & Aarabi's abstract says 213 bits/s, but the thesis table says 213 bits/minute [L0][L1]. The thesis is
  the more detailed source.
- The §3.3 numbers are a model, not a measurement. Sound levels (SPL) for "music −20 dB" at the measured volume
  are unknown: measure the music's level against room noise at 3 m with Audio Lab before choosing.

## References

- [A1] ATSC A/334:2026-04 "Audio Watermark Emission" (VP1). https://www.atsc.org/wp-content/uploads/2026/04/A334-2026-04-Audio-Watermark-Emission.pdf
- [B2] P.-W. Chen, C.-H. Huang, Y.-C. Shen, J.-L. Wu, "Pushing information over acoustic channels," ICASSP 2009. https://doi.org/10.1109/ICASSP.2009.4959860
- [B3] G. Del Galdo et al., "Audio watermarking for acoustic propagation in reverberant environments," ICASSP 2011. https://doi.org/10.1109/ICASSP.2011.5946958
- [BG] W. Bender, D. Gruhl, N. Morimoto, A. Lu, "Techniques for data hiding," IBM Systems Journal 35(3/4), 1996. https://doi.org/10.1147/sj.353.0313
- [C1] I. J. Cox, J. Kilian, F. T. Leighton, T. Shamoon, "Secure spread spectrum watermarking for multimedia," IEEE Trans. Image Processing 6(12), 1997. https://doi.org/10.1109/83.650120
- [C2] D. Kirovski, H. S. Malvar, "Spread-spectrum watermarking of audio signals," IEEE Trans. Signal Processing 51(4), 2003. https://doi.org/10.1109/TSP.2003.809384
- [D1] H. Matsuoka, Y. Nakashima, T. Yoshimura, "Acoustic communication system using mobile terminal microphones," NTT DoCoMo Technical Journal 8(2), 2006. https://www.docomo.ne.jp/english/binary/pdf/corporate/technology/rd/technical_journal/bn/vol8_2/vol8_2_004en.pdf
- [D2] Y. Nakashima, H. Matsuoka, T. Yoshimura, "Evaluation and demonstration of acoustic OFDM," Asilomar 2006 (abstract). https://doi.org/10.1109/ACSSC.2006.355061
- [D3] H. Matsuoka, Y. Nakashima, T. Yoshimura, T. Kawahara, "Acoustic OFDM: embedding high bit-rate data in audio," MMM 2008 (abstract); also IEICE Trans. Fundamentals E91-A(7), 2008. https://doi.org/10.1007/978-3-540-77409-9_47 , https://www.jstage.jst.go.jp/article/transfun/E91.A/7/E91.A_7_1652/_article
- [E1] M. Eichelberger, S. Tanner, G. Voirol, R. Wattenhofer, "Receiving data hidden in music," HotMobile 2019. https://doi.org/10.1145/3301293.3302360 (PDF https://tik-db.ee.ethz.ch/file/a1fda73960fd7bae720c35f9aae0afef/)
- [E2] M. Eichelberger, S. Tanner, G. Voirol, R. Wattenhofer, "Imperceptible audio communication," ICASSP 2019. https://tik-db.ee.ethz.ch/file/8a61c16532c1d4f9021d3aaf06f4f381/
- [EH] D. Gruhl, A. Lu, W. Bender, "Echo hiding," Information Hiding 1996. https://doi.org/10.1007/3-540-61996-8_48
- [G1] id Software, DOOM source, `linuxdoom-1.10/d_ticcmd.h`. https://github.com/id-Software/DOOM/blob/master/linuxdoom-1.10/d_ticcmd.h
- [G2] id Software, DOOM source, `linuxdoom-1.10/doomdef.h` (`TICRATE 35`). https://github.com/id-Software/DOOM/blob/master/linuxdoom-1.10/doomdef.h
- [G3] id Software, DOOM source, `linuxdoom-1.10/d_net.h` / `d_net.c` (`BACKUPTICS 12`, `NCMD_RETRANSMIT`, `ticdup`). https://github.com/id-Software/DOOM/blob/master/linuxdoom-1.10/d_net.h
- [GW] G. Gerganov, ggwave README. https://github.com/ggerganov/ggwave
- [H1] H. Lee, T. H. Kim, J. W. Choi, S. Choi, "Chirp signal-based aerial acoustic communication for smart devices," IEEE INFOCOM 2015 (abstract). https://doi.org/10.1109/INFOCOM.2015.7218629
- [K1] K. Cho, J. Choi, N. S. Kim, "An acoustic data transmission system based on audio data hiding: method and performance evaluation," EURASIP J. Audio, Speech, and Music Processing 2015:10. https://doi.org/10.1186/s13636-015-0053-x
- [L0] N. Lazic, P. Aarabi, "Communication over an acoustic channel using data hiding techniques," IEEE Trans. Multimedia 8(5), 2006 (abstract). https://doi.org/10.1109/TMM.2006.879880
- [L1] N. Lazic, "Communication over an acoustic channel using data hiding techniques," M.A.Sc. thesis, University of Toronto, 2005. https://utoronto.scholaris.ca/bitstreams/051810f2-5038-494f-96a7-1619d190caa8/download
- [M] Measurements on this PC as given in the assignment (10 ft link Shannon limits, noise slope, speaker band, RT60, clock offsets).
- [O1] Q. Wang, K. Ren, M. Zhou, T. Lei, D. Koutsonikolas, L. Su, "Messages behind the sound: real-time hidden acoustic signal capture with smartphones," ACM MobiCom 2016. https://doi.org/10.1145/2973750.2973765 (PDF https://cse.buffalo.edu/faculty/dimitrio/publications/mobicom16.pdf); journal version "Dolphin…", IEEE TMC 2019, https://doi.org/10.1109/TMC.2018.2842771
- [P1] P. Kabal, "An examination and interpretation of ITU-R BS.1387: Perceptual Evaluation of Audio Quality," McGill University TSP Lab report, 2002. https://mmsp.ece.mcgill.ca/Documents/Reports/2002/KabalR2002v2.pdf
- [P2] T. Painter, A. Spanias, "Perceptual coding of digital audio," Proceedings of the IEEE 88(4), 2000. https://doi.org/10.1109/5.842996
- [P3] J. D. Johnston, "Transform coding of audio signals using perceptual noise criteria," IEEE J. Selected Areas in Communications 6(2), 1988. https://doi.org/10.1109/49.608
- [P4] J. Herre, D. Schulz, "Extending the MPEG-4 AAC codec by perceptual noise substitution," AES Convention, 1998. https://www.aes.org/e-lib/browse.cfm?elib=8460
- [Q1] B. Chen, G. W. Wornell, "Quantization index modulation: a class of provably good methods for digital watermarking and information embedding," IEEE Trans. Information Theory 47(4), 2001. https://doi.org/10.1109/18.923725
- [Q2] M. H. M. Costa, "Writing on dirty paper," IEEE Trans. Information Theory 29(3), 1983. https://doi.org/10.1109/TIT.1983.1056659
- [Q3] F. Pérez-González, C. Mosquera, M. Barni, A. Abrardo, "Rational dither modulation: a high-rate data-hiding method invariant to gain attacks," IEEE Trans. Signal Processing 53(10), 2005. https://doi.org/10.1109/TSP.2005.855407
- [QU] Quiet Modem Project, README and `quiet-profiles.json`. https://github.com/quiet/quiet
- [R1] This repo, `audiolab/chat.py` (secret chat protocol).
- [R2] This repo, `scratch/shannon.py` (measured G(f), N(f), and the chat bit rates it prints: 143 bit/s fast, all lanes).
- [S1] R. Tachibana, "Sonic watermarking," EURASIP J. Applied Signal Processing 2004. https://doi.org/10.1155/S1110865704403138
- [SS1] Chen et al., "The design and implementation of a steganographic communication system over in-band acoustical channels" (SoundSticker), ACM Trans. Sensor Networks, 2023 (abstract). https://doi.org/10.1145/3587162
- [SS2] SoundSticker project page (sample clips with goodput). https://soundsticker.github.io/
- [T1] Y.-Y. Tai, M. F. Mansour, "Audio watermarking over the air with modulated self-correlation," ICASSP 2019. https://arxiv.org/abs/1903.08238
- [W1] Microsoft, "Low Latency Audio" (Windows drivers docs; 10 ms default shared-mode buffers). https://learn.microsoft.com/en-us/windows-hardware/drivers/audio/low-latency-audio
- [X1] A. Madhavapeddy, R. Sharp, D. Scott, A. Tse, "Audio networking: the forgotten wireless technology," IEEE Pervasive Computing 4(3), 2005. https://doi.org/10.1109/MPRV.2005.50
- [X2] V. Gerasimov, W. Bender, "Things that talk: using sound for device-to-device and device-to-human communication," IBM Systems Journal 39(3.4), 2000. https://doi.org/10.1147/sj.393.0530
