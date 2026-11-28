# Within-subject study: changes to the study site (for Jiaju)

Moderated sessions on cointent.hailab.io. Each participant plays one role in both rounds; round 1 and round 2 use different agent types (grounding / plain) and different maps (W1 / W2). Everything below builds on what the site already does.

## What the site does now (checked on the live frontend)

- The link `/?PROLIFIC_PID=<key>&cond=<A-D>` logs in with `<key>` as the session key (letters and digits only, up to 36) and sets the condition from `cond`:
  A = agent Guide, grounding; B = agent Guide, plain; C = agent Follower, grounding; D = agent Follower, plain.
- A different key opens a new session, so `P01R1` and `P01R2` already give one participant two sessions.
- The site opens the pre-study survey at the start and the post-study survey after the annotation, adding `PROLIFIC_PID`, `PROLIFIC_ID` and `cond` to the Qualtrics links.

## Done in the repository (backend, branch `grounding-act-selection`)

Please bring these into the deployed code:

- **Two new map sets, W1 and W2** (Yuewen's drawings), one map difference each:
  - W1: the pyramid is misplaced (Follower map top left);
  - W2: the suspension bridge is duplicated (the Follower map has a second one above it).

  Files: `backend/map_assets/W1_guide_map.png`, `W1_follower_map.png`, `W2_*`; grids in `backend/map_grids/W1_guide.json`, `W1_follower.json`, `W2_*`. Entries `"W1"` and `"W2"` in `MAP_SETS` (`backend/config/map_sets.py`).
- **Default map is H2.** `ACTIVE_MAP_SET = "H2"`. A session uses W1 or W2 only when the login request asks for it; anything else (missing, empty, unknown) gets H2, so the Prolific studies are unchanged.
- **The login request can name the map.** `POST /api/auth/public-session-login` now reads an optional `map` field next to `session_key` (`backend/routes/participant.py`) and passes it to `create_public_maptask_session(session_key, map_set=...)` (`backend/services/public_session_template.py`). It is read only when the session is created, so a reload or a return with the same key keeps the session's map. The session records it as `interaction.mapSet`.
- **The agents are told how many landmarks differ, per map.** Line 8 of both agent prompts (`maptask_agent_prompt.txt`, `maptask_follower_agent_prompt.txt`) is now `- {map_differences}`, filled from the session's map set:
  - H2 (and any other map): "The two maps may differ in three landmarks, including misplaced, misnamed, and duplicate landmarks." (as before);
  - W1 and W2: "The two maps may differ in one landmark."

  Both roles and both agent types (the grounding pipeline receives the same filled prompt) read the same sentence.

## Still needed in the deployed frontend

1. **Read `&map=W1` or `&map=W2` from the link** like `cond`, and send it as `map` in the login request body. Accept only `W1` / `W2`; otherwise send nothing.
2. **Read `&round=1` or `&round=2`.** Round 2: do not open the pre-study survey. Add `round` and `map` to the post-study survey link, next to `PROLIFIC_PID` and `cond`.
3. **Onboarding sentence.** If the onboarding tells participants that the maps may differ in three landmarks, show "The two maps may differ in one landmark." for W1 / W2 sessions, so the human reads the same as the agent.
4. **Qualtrics** (we do this): both surveys save `PROLIFIC_PID`, `cond`, `round` and `map` as Embedded Data.

## Links after the change

Participant P01, group 1 (human Follower, grounding first, W1 first):

```
https://cointent.hailab.io/?PROLIFIC_PID=P01R1&cond=A&map=W1&round=1
https://cointent.hailab.io/?PROLIFIC_PID=P01R2&cond=B&map=W2&round=2
```

| Group | Human role | Round 1 | Round 2 |
|---|---|---|---|
| G1 | Follower | A (grounding) | B (plain) |
| G2 | Follower | B (plain) | A (grounding) |
| G3 | Guide | C (grounding) | D (plain) |
| G4 | Guide | D (plain) | C (grounding) |

The map order alternates within each group: the first participant in a group gets W1 then W2, the next W2 then W1.

## Please check before we start

With test keys (e.g. `T01R1`, `T01R2`), one run per group:
- the agent's role and type match `cond`;
- the map shown to both sides matches `map`, and a reload keeps it;
- round 2 does not open the pre-study survey;
- the Qualtrics responses contain `PROLIFIC_PID`, `cond`, `round` and `map`;
- the session export lists `mapSet` and the condition.

Prolific studies are unaffected: links without `map` and `round` behave as now (H2, both surveys).
