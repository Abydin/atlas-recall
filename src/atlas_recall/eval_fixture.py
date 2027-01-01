"""
Synthetic notes corpus + labeled query set for `recall eval`.

Every note, name, and query below is fabricated for this package -- none of
it is real content from any real notes corpus. That's a hard requirement,
not a style choice: this module ships inside a PUBLIC package, and the
labeled set it replaces (a private internal eval script) disclosed real
client names, real project names, and the shape of real behavioral rules
just by the query phrasings, even after the memory *names* were sanitized.
Renaming the memories was not enough -- the query text itself was the
disclosure. So this fixture is authored from scratch: a small fictional
personal-notes domain (coffee, cycling, gardening, a toy side-project)
with keyword-shaped queries, paraphrase/semantic queries, and negative
controls, mirroring the SHAPE of a real labeled eval set without
containing any of its content.

Do not add real memory names, real queries, or real client/project names
here. If you're tempted to "make the eval more realistic" by copying in
something from an actual corpus, don't -- that's exactly the mistake this
file exists to avoid repeating.
"""
from __future__ import annotations

from typing import Dict, List

from .eval import Label

# filename -> full markdown content (frontmatter + body). Kept as inline
# strings rather than shipped as data files so there is nothing under
# `src/` a packaging misconfiguration could accidentally exclude, and
# nothing on disk to confuse with a real notes directory.
NOTES: Dict[str, str] = {
    "reference-espresso-grind-size.md": """---
name: reference-espresso-grind-size
description: how fine to grind beans for an espresso shot and why
priority: normal
---

For a standard espresso shot, grind fine -- close to a powder, finer than
drip coffee. Too coarse and the shot pulls too fast and tastes sour; too
fine and it chokes the machine and pulls bitter. Adjust in small steps and
time the shot; 25-30 seconds for a double is the usual target.
""",
    "reference-sourdough-starter-feeding.md": """---
name: reference-sourdough-starter-feeding
description: daily feeding ratio and schedule for a sourdough starter
priority: normal
---

Feed the starter once a day at room temperature, or once a week if kept
in the fridge. Use a 1:1:1 ratio of starter, flour, and water by weight.
Discard most of the old starter before each feed so it doesn't outgrow the
jar.
""",
    "reference-bike-chain-lubrication.md": """---
name: reference-bike-chain-lubrication
description: when and how to lubricate a bike chain
priority: normal
---

Lubricate the chain every 100-150 miles, or sooner if it starts to squeak
or you've ridden in the rain. Wipe the chain clean first, apply a drop of
lube to each link, then wipe off the excess -- excess lube just attracts
grit.
""",
    "reference-garden-watering-schedule.md": """---
name: reference-garden-watering-schedule
description: how often to water raised garden beds in summer
priority: normal
---

Raised beds dry out faster than in-ground soil. In summer heat, water
deeply every other day rather than a little every day -- shallow frequent
watering encourages shallow roots. Check soil moisture an inch down before
watering; if it's still damp, skip a day.
""",
    "reference-passport-renewal-checklist.md": """---
name: reference-passport-renewal-checklist
description: documents needed to renew an expiring passport
priority: normal
---

Bring the expiring passport, a recent passport photo, the completed
renewal form, and the fee. Processing takes several weeks -- start the
renewal at least three months before any planned travel that needs it.
""",
    "feedback-standup-notes-format.md": """---
name: feedback-standup-notes-format
description: how daily standup notes should be written for the team
priority: high
---

Standup notes should be three short lines: what got done yesterday, what's
planned today, and any blocker. No paragraphs, no status essays -- if it
needs more than three lines, it belongs in a separate written update
instead.
""",
    "feedback-code-review-comment-tone.md": """---
name: feedback-code-review-comment-tone
description: how to phrase review comments so they land as helpful, not harsh
priority: high
---

Phrase a review comment as a question or a suggestion, not a verdict.
"Why not use a set here instead of a list?" lands better than "this is
wrong". Praise something specific when it's genuinely good, don't only
comment on problems.
""",
    "feedback-pr-title-convention.md": """---
name: feedback-pr-title-convention
description: the naming convention for pull request titles on this team
priority: normal
---

PR titles follow `type: short summary` -- type is one of fix, feat,
chore, docs, refactor. Keep the summary under 60 characters and in the
imperative mood ("add", not "added").
""",
    "project-orchard-app-roadmap.md": """---
name: project-orchard-app-roadmap
description: near-term feature roadmap for the Orchard toy project
priority: normal
---

Orchard is a small toy app for tracking fruit tree harvests. Next up:
per-tree harvest logging, a simple yield chart, and CSV export. See
[[project-orchard-app-database-schema]] for how harvests are stored.
""",
    "project-orchard-app-database-schema.md": """---
name: project-orchard-app-database-schema
description: table layout for the Orchard app's harvest tracking database
priority: normal
---

Two tables: `trees` (id, name, species, planted_year) and `harvests` (id,
tree_id, date, weight_kg). A harvest always belongs to exactly one tree;
deleting a tree cascades to its harvests.
""",
    "reference-home-router-port-forwarding.md": """---
name: reference-home-router-port-forwarding
description: how to set up port forwarding on the home router
priority: normal
---

Log into the router's admin page, find the port forwarding section, and
map the external port to the internal device's local IP and port. Give
that device a static local IP first, or the mapping breaks the next time
the router hands out a new address.
""",
    "reference-houseplant-watering-signs.md": """---
name: reference-houseplant-watering-signs
description: visual signs a houseplant is over- or under-watered
priority: normal
---

Drooping, yellowing leaves that feel soft usually mean overwatering; dry,
crispy brown edges usually mean underwatering. Check the soil an inch
down before watering either way rather than going by a fixed schedule.
""",
}

# (query, expected_note_name_or_None). None marks a negative control --
# nothing in the fixture corpus should clear the admission floor for it.
# Deliberately mixes keyword-shaped queries (BM25's strength) with
# paraphrase/semantic queries (dense's strength, when dense is enabled)
# so a reader can see both retrievers' characteristic behavior.
LABELS: List[Label] = [
    # keyword-shaped
    ("espresso grind size fine or coarse", "reference-espresso-grind-size"),
    ("sourdough starter feeding ratio", "reference-sourdough-starter-feeding"),
    ("bike chain lubrication squeak", "reference-bike-chain-lubrication"),
    ("raised bed watering schedule summer", "reference-garden-watering-schedule"),
    ("passport renewal documents needed", "reference-passport-renewal-checklist"),
    ("standup notes three lines format", "feedback-standup-notes-format"),
    ("code review comment tone harsh", "feedback-code-review-comment-tone"),
    ("pr title naming convention", "feedback-pr-title-convention"),
    ("orchard app harvest database schema", "project-orchard-app-database-schema"),
    ("router port forwarding static ip", "reference-home-router-port-forwarding"),
    # paraphrase / semantic (favor dense when it's enabled)
    ("my espresso shot tastes sour what's wrong", "reference-espresso-grind-size"),
    ("how do I keep my sourdough alive", "reference-sourdough-starter-feeding"),
    ("my bike chain keeps squeaking", "reference-bike-chain-lubrication"),
    ("how often should I water my vegetable beds in the heat", "reference-garden-watering-schedule"),
    ("what do I need to bring to renew my passport", "reference-passport-renewal-checklist"),
    ("what should a daily team update look like", "feedback-standup-notes-format"),
    ("how do I give feedback on someone's code without being mean", "feedback-code-review-comment-tone"),
    ("plan for the fruit tracking side project", "project-orchard-app-roadmap"),
    ("my houseplant's leaves are turning yellow and mushy", "reference-houseplant-watering-signs"),
    # negative controls -- nothing should clear the admission floor.
    # Mix easy negatives (no shared vocabulary) with hard negatives sharing
    # plausible lexical cues. These expose false admits that disjoint words miss.
    ("how does Orchard track harvests and database schema", ["project-orchard-app-roadmap", "project-orchard-app-database-schema"]),
    ("favorite jazz trumpet solo recordings", None),
    ("volcano eruption evacuation procedures", None),
    ("zzqx random token matching nothing in this corpus", None),
    ("what is the best jazz chain for a trumpet?", None),
    ("does my neighbor's cat like coffee shops", None),
    ("can I renew my car registration?", None),
    ("how can I charge my electric bike battery", None),
]
