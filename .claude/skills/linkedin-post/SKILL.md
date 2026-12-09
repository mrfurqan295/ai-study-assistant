---
name: linkedin-post
description: Use when the user wants a LinkedIn or other build-in-public post about a project, a milestone or a lesson learned.
---

# Draft a build-in-public post

The post is for other people (recruiters, engineers, fellow learners), not for
the user: plain words, no internal jargon, one idea that sticks.

## Sources (read, don't invent)
- CLAUDE.md Decisions log **[project]**: the lessons, each with a number.
- The latest eval results (README table **[project]**).
- The live link and demo video, if they exist; otherwise leave `[LIVE LINK]` / `[VIDEO]`.

## The post has exactly these parts, in this order
1. **Hook** (1-2 lines): a surprising, specific result with a number. It must make
   sense to someone who has never heard of the project.
2. **What I built** (2-3 lines): what it does for its user, and the constraint that
   makes it interesting (for example "no AI frameworks").
3. **One lesson** (3-5 lines): a single lesson from the Decisions log: the mistake
   or surprise, the measurement, the fix, the before/after numbers.
4. **Proof** (1-2 lines): eval numbers and what the whole build cost.
5. **Link + ask** (1-2 lines): live demo, repo, and one question that invites replies.
6. **3-5 hashtags.**

## Rules
- 150-250 words. Short paragraphs; LinkedIn cuts after ~3 lines with "see more".
- Every number comes from a source above. Never round up or invent one.
- First person, the user's voice. No "excited to announce", no emoji walls.
- Save the draft to `docs/linkedin_post.md` **[project]**; the user posts it themselves.
- Offer one alternative hook built on a different lesson.

## Done when
- [ ] All six parts present, in order, 150-250 words
- [ ] Every number traceable to the Decisions log or eval results
- [ ] Placeholders for links that don't exist yet are clearly marked
