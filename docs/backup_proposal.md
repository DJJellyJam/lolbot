# Backup of the price log and paper picks: proposal

**Status:** approved by the user on 2026-12-24 with a USB drive; built as `lolbot.backup`, waits for the drive letter. `data/props` (typed-in player lines) is copied as well. No cloud upload.

## What can't be downloaded again

| Data | Now | Expected growth |
|---|---|---|
| Price log and order books, `data/prices/` | 23 MB after two partial days, only props and futures so far | see below |
| Paper picks, settlements, logged inputs, trained models, `data/paper/` | under 20 KB | about 2 MB a day in season, mostly one stored model (about 200 KB) per data update that led to a logged row |
| Run records, `data/status/` | under 100 KB | negligible |

**Growth of the price log**

- Props and futures: 13 MB a day raw, 1.2 MB as gzip (finished days are compressed already).
- Kalshi match markets: 19,234 markets of 2026, open a median of 75 hours, would have given 6.9 million rows at one every 10 minutes. A row is about 1.6 KB
  with its full order book (book size measured today on open Kalshi CS2, Valorant and NBA markets: about 1 KB), about 0.3 KB compressed. That makes about 2 GB a year, and 0.5 GB in the busiest
  month (August).
- Polymarket US and Polymarket: not measured, assumed at most another 1 GB a year.

| | Compressed | Raw |
|---|---|---|
| Per day, January | about 2–4 MB | 13–25 MB |
| Per day, busiest month | about 20–30 MB | about 100–150 MB |
| All of 2027 | **about 3–4 GB** (plan for 10) | not kept |

Any USB drive of 32 GB or more is enough for several seasons.

## Proposed copy

- **When:** once a day after the 07:30 update. If the drive or computer isn't there, it is tried again at every update; after 3 days without a good copy, `ERRORS.txt` says so.
- **What:** the three folders above. Finished days once; today's price file, the picks and the status files again each day.
- **Encrypted before it leaves the laptop:** AES-256-GCM with a key made from a passphrase (scrypt). Windows 11 Home can't create an encrypted USB
  drive itself. This needs one Python package, `cryptography` (a few MB); I would install it only with your OK.
- **The passphrase:** you choose it and keep it somewhere other than this laptop. The daily task needs the key, so it is kept in `%USERPROFILE%\.lolbot\`, protected by your Windows sign-in.
  Without the passphrase the copies can't be opened if the laptop is gone.
- **Checked:** every new file is read back from the drive, decrypted and compared by SHA-256. Once a month a full test restore into a temporary folder.
- **Old copies:** picks and status files keep the last 30 daily versions, so a damaged file can't replace the only good one. Nothing in `data/` is ever changed or deleted by the backup.
- **Kalshi's rule:** its data may not go to third parties. A drive or computer you own is fine.

## Where: the choice

| | USB drive | Another computer you own |
|---|---|---|
| Setup | plug in, tell me the drive letter | a shared folder on it that this laptop can reach |
| Protects against | laptop failure; not theft or fire if it stays plugged in | the same, and it can stand in another room |
| Weak point | it has to be plugged in | it has to be on at the same time |

**Recommendation:** a USB drive (32 GB or more), plugged in whenever the laptop is on its charger.
