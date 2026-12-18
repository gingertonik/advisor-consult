# advisor-consult

Lets the model running any Hermes session consult a stronger advisor model, whatever provider the session is on. Modeled on Claude Code's `/advisor`, but provider-agnostic, and the advice is readable plain text.

- `/advisor` chooses the advisor. It never runs a consult itself.
- The session model consults through the `consult_advisor` tool, on its own judgment or because you asked it to ("consult the advisor before you continue").
- The advisor reads the session transcript (tool calls and results included) and replies with advice. It has no tools and cannot act.

## Install

Needs a [Hermes Agent](https://hermes-agent.nousresearch.com) install. One command, then the two one-time flags:

```bash
hermes plugins install gingertonik/advisor-consult --enable

hermes config set plugins.entries.advisor-consult.llm.allow_provider_override true
hermes config set plugins.entries.advisor-consult.llm.allow_model_override true
```

The install clones the repo and finishes with `✓ Plugin advisor-consult enabled`. Restart the gateway (`hermes gateway restart`) for it to take effect. Plugin tools are deferred to the next session, so start a fresh session before using `consult_advisor`. Then pick an advisor: `/advisor <model> --provider <slug> --global` saves it as the default (`auxiliary.advisor`); the defaults in the Config section below target a Claude subscription, so point them at your own provider if that is not what you run.

## `/advisor`

| Form | Effect |
|---|---|
| `/advisor` | TUI (with the patch): opens the `/model` picker titled "Advisor model". Elsewhere: status plus a numbered list of configured models. |
| `/advisor <n>` | Pick entry n from the last list. |
| `/advisor <opus\|fable\|sonnet\|haiku\|model> [--provider <slug>] [--reasoning <level>] [--global]` | Set the advisor. `--global` saves it as the default in `auxiliary.advisor`; otherwise it applies to this session only. |
| `/advisor status` | Current advisor, fallback, consults and advisor tokens used this session, last consult. |
| `/advisor off` / `on` | Turn the advisor off or on for this session. The tool stays registered (prompt-cache safe) and replies that it is off. |
| `/advisor ask <focus>` | Sends "Consult the advisor about <focus> before continuing." as your message. |

A session-only `--reasoning` is not sent to the advisor (the plugin model API has no reasoning parameter). Use `--global`, or `hermes config set auxiliary.advisor.reasoning_effort <level>`.

## Config (`auxiliary.advisor`, defaults shown)

```yaml
provider: claude-subscription-directsdk-experimental
model: claude-fable-5-2
reasoning_effort: ""
timeout: 300
fallback_chain: [{provider: claude-subscription-directsdk-experimental, model: claude-opus-5-5}]
max_transcript_tokens: 150000      # per consult
max_consults_per_session: 12       # per conversation; delegate_task children share the parent's
max_session_input_tokens: 1500000  # per conversation
max_output_tokens: 8000
allow_unattended: false            # kanban workers (per profile); cron jobs opt in by listing `advisor` in enabled_toolsets
enabled: true                      # false = off by default; `/advisor on` turns it on for one session
```

Install-time flags (set once): `plugins.entries.advisor-consult.llm.allow_provider_override: true` and `allow_model_override: true`, so a session-only choice can route the call.

Provenance: a reply from any model outside the chosen advisor and its `fallback_chain` is rejected, so the session never receives its own model's output labeled as advice.

Log: one JSON line per consult in `$HERMES_HOME/advisor-consult/consults.jsonl` (route, model that answered, tokens, latency, error; no transcript content).

## TUI picker patch

The picker change lives in the Hermes checkout, inside the consolidated local patch `~/.hermes/patches/local-state-<base>.patch`. `hermes update` reverts it; restore by applying the update's autostash (procedure in the hermes-agent skill, "Local patches across `hermes update`"), rebuild `ui-tui`, then restart the TUI. Without the patch, `/advisor` falls back to the numbered list.

## Keeping the tool visible

Hermes hides plugin tools behind tool search by default. Local models (e.g. a self-hosted Qwen) then call `consult_advisor` by name, the server rejects the undeclared name, and the call is lost. The eager change (`~/.hermes/patches/tool-search-eager.patch`, also inside the consolidated local-state patch) adds `tools.tool_search.eager`, a list of tools that always stay in tools[]; config sets it to `[consult_advisor]`. Restore it after `hermes update` as described in the hermes-agent skill, then restart the gateway.

## Unprompted use

The tool description says when to consult; `/advisor` only picks the model. From 2026-12-18 `~/.hermes/SOUL.md` ("Before you act or report") also tells every session to consult before committing to an approach, on a repeated error, and before declaring substantial work done. Every consult logged up to 2026-12-17 23:55 was explicitly requested. To measure the nudge, count later `consults.jsonl` entries whose session's user messages never mention the advisor, split by session model.

## Tests

`./run-tests.sh` (all) or `./run-tests.sh consult` (one module).
