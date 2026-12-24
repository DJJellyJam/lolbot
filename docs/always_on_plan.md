# Always-on machine: plan (2026-12-23, not built)

**Recommendation: a small home PC with Windows.** Nothing has to be rewritten, it sits where you are, and it is cheaper than a cloud server
after about 6 to 12 months. Until then, the laptop with the charger in and the lid open costs nothing: it ran all night on December 22–23 without a missed run.

| | Laptop, plugged in | Small home PC (N100/N150, 16 GB) | Cloud server (Linux, 8 GB, US region) |
|---|---|---|---|
| Cost | $0 | about $230–450 once, then about $1–2 a month in power (6–10 W) | about $40–50 a month (Vultr about $40, Lightsail about $44, DigitalOcean about $48) |
| Work to move | none | about 1–2 hours of yours: copy, sign in, register the tasks | code changes below, then a week of running side by side |
| Weak point | closing the lid, unplugging, travelling | home power or internet failure (a small battery backup is about $60–80) | datacentre address; Linux upkeep; your logins on a rented machine |

Prices are from comparison sites, not the sellers' own pages; check before buying. The battery-backup and power figures are estimates. The project needs about 3 GB of data,
3 GB of memory at peak and a 12-minute update twice a day. An N100 is slower than the laptop, so expect a longer update.

**What changes from Windows Task Scheduler**
- *Home PC:* nothing in the code. Copy the project folder, create `.venv`, register the four tasks, set "never sleep", sign in to Windows automatically after a restart.
- *Cloud:* four systemd timers replace the tasks and the `.ps1` wrappers; the update lock (`msvcrt`, in `daily.py`) needs its Linux version; time zone set to US Central (the update
  times are local); keep-awake and battery checks already do nothing outside Windows. Then the tests and two dry runs.
- Run both machines side by side for a week, compare the price logs, then switch the laptop's tasks off. Only one machine may write the paper log.

**Moving the login files** (`%USERPROFILE%\.lolbot\`: Google client and token, Leaguepedia bot password)
- Never by email, chat, Git or a cloud drive. Home PC: a USB stick, wiped afterwards, or better: sign in again on the new machine and create a second Leaguepedia bot password.
- Cloud: sign in to Google on the laptop, copy the files over SSH (key login only, no passwords), readable only by the lolbot user. Keep server backups off, or encrypted.
- After the move, revoke the old Google token and the old bot password. The Google access is read-only plus the app's own temporary files. No trading keys on either machine.

**Do the venues allow it?** (Read on 2026-12-23. Not legal advice.)
- **Kalshi.** The Developer Agreement (v1.1) applies to anyone using the API, with or without a key. It says nothing about where the program runs. It does say: you must be a Kalshi
  member; the API is only for your own trading; storing data is allowed only for that purpose; **data may not be shared with third parties**. This applies on the laptop today as much as on a server.
- **Polymarket US.** Its documentation says the market-data endpoints need no key and allow 25 requests a second per address. **Support confirmed on 2026-12-23 that our use is fine** (reply saved by the user). I could not read its Terms of Service myself
  (the page needs a browser). A third party quotes section 5 as "personal, non-commercial use in connection with your trading" with "scraping, bulk downloads" barred unless licensed.
  Its website checks location for trading and refuses VPNs or proxies; whether reading is affected isn't stated. A cloud address could be taken for a proxy.
- **Leaguepedia and Google Drive:** normal signed-in use, no location rule found.
- Any real trading later is tied to your own location. That is a second reason for the home PC.

**Before anything is bought, from you:** (1) ~~confirm you are a Kalshi member~~ (confirmed 2026-12-23); (2) ~~read polymarket.us/tos sections 5 and 7~~ (settled: Polymarket US support confirmed on 2026-12-23 that this use of the API is fine; the user has the reply saved).

Sources: [Kalshi Developer Agreement](https://assets.kalshi.com/Kalshi-Developer-Agreement.pdf), [Polymarket US rate limits](https://docs.polymarket.us/api-reference/rate-limits.md),
[Polymarket US data guide](https://docs.polymarket.us/data-guide/overview), [second-hand quote of its terms](https://github.com/doyledettro-maker/predictium-api/pull/4),
[server prices 1](https://tech-insider.org/digitalocean-vs-vultr-vs-aws-lightsail-2026/), [server prices 2](https://www.comparisonhost.com/blog/digitalocean-vs-vultr-vs-hetzner-2026),
[mini PC prices](https://budgethomelab.com/articles/intel-n150-vs-n100-mini-pc-homelab/), [mini PC power](https://bishalkshah.com.np/blog/low-power-homelab-n100-mini-pc).
