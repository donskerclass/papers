# Papers

A personal daily ranking of new arXiv preprints, published at
<https://donskerclass.github.io/papers/>.

Every weekday night a GitHub Actions job fetches the last week of new submissions
in the watched arXiv categories and scores each paper on four criteria:

| criterion | compared against | profile file |
|---|---|---|
| your work | my own papers | `profile/own_papers.yaml` |
| favorites | papers from my year-end "papers I liked" posts and Bluesky | `profile/favorites.yaml` |
| interests | short written descriptions of what I want to see (and what to push down) | `profile/interests.yaml` |
| reading | my whole Zotero library: a tf-idf classifier plus nearest neighbours | `data/library/` (built locally) |

The page shows a few papers from the latest listing under each criterion, then
everything from the week, ranked. `profile/config.yaml` sets the categories,
weights and the embedding model. The site's "How it works" page describes the
method in full.

## Style marker (experimental)

Titles whose abstract scores at or above a threshold on
[Wizard Boxer](https://github.com/benjamin-recht/wizard-boxer)'s neural text
classifier (release v0.2.0, MIT; a fine-tune of Answer.AI/LightOn's Apache-2.0
ModernBERT-base) get a small ✱, explained in neutral terms on the "How it
works" page. The score is saved per paper as `style_score` in `papers.json`; it
is not part of the ranking. Settings are under `detector:` in
`profile/config.yaml` (`show_on_site: false` keeps the marker to the email). It
needs the optional extra, `uv sync --extra detector` (the workflow installs it),
adds about a minute to a run on CPU, and downloads ~300 MB of weights to
`.cache/detector` the first time. Without the extra, or if it fails, the run
goes on without markers.

## Editing the profile

Edit the YAML files in `profile/` (on GitHub or locally) and push. The workflow
reruns on every push to `profile/`, looks up abstracts for any new arXiv ids,
DOIs or titles, and commits the lookups to `data/profile_cache.json`.

## Refreshing the reading library (laptop only)

The library model is fitted on the laptop, because it reads the local Zotero
database, and only derived data is committed. Refresh it now and then:

```sh
uv run paperboard build-library          # re-export Zotero, fetch background sample, refit
git add data/library && git commit -m "Refresh library model" && git push
```

`--skip-background` reuses the cached background sample under `local/`.
Nothing under `local/` (the Zotero export, with titles and abstracts) is ever
committed.

## Running locally

```sh
uv sync
uv run paperboard run      # writes site/index.html
open site/index.html
```

## Daily email

After each nightly run the workflow emails the day's page: the four highlight
sections with abstracts and the top of the latest listing's ranked list in the body, and the
full page attached as `papers-YYYY-MM-DD.html` (dated by arXiv listing) for the
record. It is sent through Resend or Gmail (see below); pushes that only
edit the profile don't send mail. A manual run sends mail only if "Also send the
email" is ticked.

One-time setup, either option (the workflow uses Resend if its key is set,
otherwise Gmail; with neither, the email job skips itself). Each `gh secret set`
prompts for the value, so nothing lands in shell history or in the repo.

**Option A, Resend** (free tier, 3,000 emails/month; works for any account):

1. Sign up at <https://resend.com> with the address the email should go to, and
   create an API key (permission "Sending access" is enough).
2. `gh secret set RESEND_API_KEY --repo donskerclass/papers` and
   `gh secret set MAIL_TO --repo donskerclass/papers` (the sign-up address).

**Option B, Gmail SMTP** (needs 2-Step Verification, which is what makes the
app-passwords page available):

1. Create an app password at <https://myaccount.google.com/apppasswords>.
2. `gh secret set MAIL_USERNAME`, `MAIL_TO` and `MAIL_PASSWORD` (each with
   `--repo donskerclass/papers`): the Gmail address, the destination, and the
   16-character app password.

## Schedule

GitHub's own `schedule` trigger fires about six and a half hours late for this
repo, so the nightly run is started by [cron-job.org](https://cron-job.org)
(free), which calls the workflow's `workflow_dispatch` endpoint with
`scheduled: true`. That input makes the run behave like a scheduled one: it
exits early if today's listing is already live and complete, and emails only a
listing that is new or has grown. The native crons in `daily.yml` stay as a
late backup.

arXiv's OAI-PMH feed fills a listing in over a few hours after the 20:00 ET
announcement, so the first run often catches only 55–90% of it. Each build
counts the papers arXiv's RSS feed lists for the listing that the harvest
hasn't seen yet (`run.n_missing` in `papers.json`); while that is above zero,
later runs rebuild, and when a rebuild finds more papers the email goes out
again with `[updated]` in the subject. If the RSS feed can't be read, a run
treats the listing as complete.

One-time setup:

1. Create a fine-grained token at <https://github.com/settings/personal-access-tokens/new>:
   repository access "Only select repositories" → `donskerclass/papers`,
   permission **Actions: Read and write** (nothing else). Note the expiry date;
   the job starts failing with 401 once it passes.
2. At cron-job.org, create a job:
   - URL `https://api.github.com/repos/donskerclass/papers/actions/workflows/daily.yml/dispatches`
   - Schedule: custom, Mon–Fri at 02:47 and 05:47, timezone UTC
   - Advanced → request method **POST**, headers
     `Accept: application/vnd.github+json`,
     `Authorization: Bearer <token>`, `X-GitHub-Api-Version: 2022-11-28`,
     body `{"ref":"main","inputs":{"scheduled":"true"}}`
   - Notify on failure. A successful call returns HTTP 204.

arXiv announces at 00:00–01:00 UTC, so the 02:47 call normally does the work
and the 05:47 one exits early (it catches days when arXiv's feed was late).

## Optional API keys

Everything works without keys. Abstract lookups use arXiv, Crossref and
Semantic Scholar's anonymous tiers, which are slow but sufficient. If they get
too slow, free keys for [OpenAlex](https://openalex.org) and
[Semantic Scholar](https://www.semanticscholar.org/product/api) can be set as
environment variables `OPENALEX_API_KEY` / `S2_API_KEY` (and as repository
secrets for the workflow).

## Planned sources

EconPapers/RePEc (computational economics, econometrics) and Semantic Scholar
recommendations.
