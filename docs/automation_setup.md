# lolbot: one-time setup for automated data

Written 2026-12-21. Everything here is **read-only data access** set up by you, under the
ground-rule change of 2026-12-21. No betting or trading account is involved. The secrets
go in `%USERPROFILE%\.lolbot\` (for example `C:\Users\<you>\.lolbot\`), which is outside the repo
and never committed.

Create that folder once in PowerShell:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.lolbot"
```

## 1. Google Drive API for Oracle's Elixir (about 10 minutes)

The public download link for the OE files often fails with "Quota exceeded". Downloading
through the Drive API with your own Google account avoids this. lolbot uses only
Python's standard library for this, so there is nothing to install.

It asks for two scopes (your choice, 2026-12-21):
- `drive.readonly`: lists and reads files.
- `drive.file`: can create and delete only the files lolbot itself creates.

To avoid the quota on the shared OE files, lolbot copies each file into your Drive,
downloads the copy and deletes it, even when the download fails. Leftover copies named
`lolbot-tmp-*` are cleaned up at the start of the next run. If copying fails, it downloads
the original directly.

1. Open https://console.cloud.google.com/ and sign in with your Google account.
2. **Create a project:** use the project picker at the top, then **New project**. Name it
   `lolbot` and click **Create**, then select it.
3. **Enable the Drive API:** go to **APIs & Services → Library**, search for "Google Drive
   API", open it and click **Enable**.
4. **OAuth consent screen:** go to **APIs & Services → OAuth consent screen**. In newer
   consoles this is called **Google Auth Platform**; click **Get started**.
   - App name: `lolbot`. User support email: your address.
   - Audience: **External**. This is the only choice for a personal Gmail account.
   - Contact email: your address. Accept the policy and click **Create**.
5. **Scopes:** go to **Data Access → Add or remove scopes**. Tick
   `https://www.googleapis.com/auth/drive.readonly` and
   `https://www.googleapis.com/auth/drive.file`, then click **Update** and **Save**.
6. **Audience:**
   - Under **Test users**, add your own Gmail address.
   - Then click **Publish app** and confirm **In production**.
   - Why: in "Testing" status Google expires the sign-in after 7 days, so the scheduled job
     would stop every week. A production app that nobody else uses doesn't need Google's
     verification; you'll just see an "unverified app" warning when you sign in.
7. **Client:** go to **Clients → Create client**.
   - Application type: **Desktop app**. Name: `lolbot desktop`. Click **Create**.
   - Click **Download JSON** and save the file as
     `%USERPROFILE%\.lolbot\google_client_secret.json`.
8. **Sign in once** from the project folder:

   ```powershell
   $env:PYTHONPATH = "$PWD\src"
   .\.venv\Scripts\python.exe -m lolbot.gdrive login
   ```

   - A browser opens. Choose your account.
   - On "Google hasn't verified this app", click **Advanced → Go to lolbot (unsafe)**.
     This is your own app.
   - Allow both permissions: "See and download all your Google Drive files" and "See,
     edit, create and delete only the specific Google Drive files you use with this app".
   - The tab says "sign-in received". The refresh token is saved to
     `%USERPROFILE%\.lolbot\google_token.json`.
9. **Check:** run `.\.venv\Scripts\python.exe -m lolbot.gdrive check`. It should list the
   Oracle's Elixir CSVs with their sizes and dates.

Notes:
- The token can read every file in your Drive, but it can change or delete only the
  copies lolbot creates. lolbot only ever lists and
  downloads the public OE folder. You can revoke it at any time at
  https://myaccount.google.com/permissions (entry "lolbot").
- If you revoke it, the daily job writes `logs\ERRORS.txt` saying to run `gdrive login` again.
- **Fallback:** if the Drive API fails, the downloader tries the public link. If both fail,
  the existing CSV is left untouched, and the Leaguepedia bridge (section 3) covers recent
  games until the next successful download.
- **Tested 2026-12-21:** the 2026 file (80.2 MB) was downloaded through a copy. The copy
  was deleted and nothing was left in Drive or the trash. A second run skipped the file
  because its MD5 was unchanged.

## 2. Leaguepedia bot password (about 3 minutes)

Anonymous Leaguepedia queries are throttled hard, so lolbot waits 10 seconds between
requests. With a bot password, lolbot signs in and waits 2 seconds instead. It still
backs off whenever Leaguepedia says "rate limited".

1. Sign in to (or create) a Fandom account at https://www.fandom.com/.
2. Open https://lol.fandom.com/wiki/Special:BotPasswords.
3. Bot name: `lolbot`. Click **Create**.
4. Grants: leave only **Basic rights**, which is enough for reading. Don't tick any
   editing, uploading or high-volume editing grants.
5. Click **Create**. The page shows a login name like `YourName@lolbot` and a password.
   The password is shown only once.
6. Save both in `%USERPROFILE%\.lolbot\leaguepedia.json`:

   ```json
   {"username": "YourName@lolbot", "password": "the-generated-password"}
   ```

7. **Check:** run `.\.venv\Scripts\python.exe -m lolbot.leaguepedia recent`. The first line
   should read `Leaguepedia: signed in as YourName@lolbot`. If sign-in fails, lolbot
   carries on anonymously and says so in the log.

You can delete or reset the bot password on the same page at any time.

## 3. What runs automatically

| Task Scheduler task | When | What |
|---|---|---|
| `lolbot-daily-update` | Daily at 07:30 and 19:30 local time | `scripts\update_daily.ps1` runs `python -m lolbot.daily`. Steps: OE download (Drive API, then public link) → Leaguepedia scoreboards for the last 10 days → bridge rows (Leaguepedia games OE doesn't have yet, in OE format) → processed tables, ratings and features → roster moves and schedule → 2027 team identity → next season's tournaments and rosters (weekly) → Polymarket US price history → settlement of paper picks. In January the new year's OE file is optional (a warning until OE starts it). It first waits up to 30 minutes for the network, and tries each failed download up to 4 times (30 s, 2 min, 5 min apart). |
| `lolbot-update-watch` | Every 10 minutes from 2026-12-23 | `scripts\run_update_watch.ps1` runs `python -m lolbot.watch`: runs the daily update again when it failed, was killed (sleep, shutdown) or never ran (20 minutes apart, from the 4th try 3 hours apart); otherwise, when Leaguepedia shows a finished match the data lacks, a short update (scoreboards → bridge rows → processed tables). Log: `logs\update_watch.log`. |
| `lolbot-paper-picks` | Every 10 minutes from 2027-01-02 00:03 | `scripts\run_paper_picks.ps1`: Leaguepedia schedule (hourly) → paper picks for matches starting 0.5–48 h from now (half stake beyond 24 h, H35), one pick per venue and series, the first time the edge appears (H27) → settlement (hourly). No orders. Log: `logs\paper_picks.log`. |
| `lolbot-price-logger` | Every 10 minutes since 2026-12-22 | `scripts\run_price_logger.ps1 --include-props` takes snapshots of Kalshi, Polymarket and Polymarket US. On Kalshi and Polymarket US it records the full order book of every LoL match market from the first run that sees it (international Polymarket: top 10 levels within 48 hours of the start). `data\prices\market_index.json` holds when each market was first seen and first had both sides quoted. |

Where to look:
- `logs\ERRORS.txt` exists only when something failed or data is stale. It says which
  step failed and what to do.
- `data\status\update_state.json` says whether the last full and short updates are running, ok, failed or offline. A state
  that stays "running" with nothing running means the update was killed; the watcher then runs it again.
- `data\status\last_run.json` holds every step's exit code and the freshness checks.
- `logs\daily\YYYY-MM-DD.log` has the full output of each run. `logs\daily_runs.log` has
  one line per step.
- `logs\price_logger.log` has the logger output.

Freshness checks during the season:
- error: the model's newest game (OE plus bridge) is more than 36 hours behind Leaguepedia;
- warning: OE itself is more than 72 hours behind;
- error: the newest price snapshot is older than 1 hour (from 23 December).

Added in part M (2026-12-23):
- `data\reports\weekly_YYYY-MM-DD.md`: weekly summary, written by the daily update on Mondays from 2027 (`python -m lolbot.season_report`).
- `data\reports\FIRST_MARKET.md`: pass/fail note on the first real LoL match market, written by the update watcher.
- Price files older than 3 days are compressed after a check that the copy reads back the same.
- `scripts\wake_check.ps1`: shows whether a task really ran while the laptop slept.

The window flashes briefly when a task starts. The tasks run only while you are signed in
to Windows.

## 4. Pre-match lineups: no usable source yet

Checked 2026-12-21. None of these can be used under the project's rules:
- **LPL official site (lpl.qq.com):** its public schedule and score JSON
  (`LOL_MATCH2_MATCH_HOMEPAGE_BMATCH_LIST_*.js`, `searchBMatchInfo`) has no lineup field.
  Starting lineups are published as images on Weibo and in media reposts (17173, Sina).
  Weibo has no keyless API. The reposts are free text whose terms I couldn't read
  (17173's terms page was down; robots.txt blocks `/qqhcs/`).
- **Rotowire** (LPL, LCK, LEC, LCS "expected and starting lineups"): its Terms of Service
  forbid automated access without written consent.
- **lolesports.com:** its API needs an `x-api-key`, so it's excluded.
- **Leaguepedia:** lineups appear only after games are played.
- **LCK (Naver, lck.co.kr), LEC, LCS, LTA, LCP and the European regional leagues:** no
  public, keyless, machine-readable pre-match lineup source found.

## Sleep and battery (2026-12-22)

All tasks are set to wake the laptop (`WakeToRun`) and to start and keep running on battery (the
user's choice). Windows power settings at that date: plugged in, wake timers on and never sleeps by
itself; on battery, **wake timers off** and sleep after 3 minutes. So an unplugged sleeping laptop is not
woken. To allow it: `powercfg /setdcvalueindex SCHEME_CURRENT SUB_SLEEP RTCWAKE 1; powercfg /setactive SCHEME_CURRENT`
(affects every program's wake timers, and drains the battery).

### Missed runs

- `python -m lolbot.runs --hours 24` lists the runs of the price logger and paper picks and every gap; the
  daily update puts gaps in its warnings. Records: `data\status\runs.jsonl`.
- While a task runs it asks Windows to stay awake; otherwise a woken laptop sleeps again after 2 minutes. On battery Windows can
  still suspend it (on 2026-12-22 one step took 6 hours that way).
- To avoid missed runs, keep the laptop plugged in. Plugged in, its sleep timer is off and closing the lid does nothing, and
  programs keep running. Windows logs "entering Modern Standby" when the screen turns off after 10 minutes, but on
  2026-12-22 17:10-18:06 it recorded no actual sleep (event 507: SleepEntered=false);
  unplugged it sleeps after 3 minutes or when the lid closes, and no task can wake it.
