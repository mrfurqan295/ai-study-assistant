"""Build evals/docs/photosynthesis_notes.pdf from the notes written below.

The notes are original (written for this project), so the eval set has no
copyright question hanging over it. Each page covers its own topic on purpose:
the eval questions name the page an answer must come from, and that is only a
fair test if every fact lives on exactly one page.

Uses only the standard library. A PDF is plain text objects plus a byte-offset
table, and writing one by hand is about 60 lines - no reportlab needed.

Run:  python -m evals.make_sample_pdf
"""

from __future__ import annotations

import textwrap
from pathlib import Path

OUT_PATH = Path(__file__).parent / "docs" / "photosynthesis_notes.pdf"

# Letter paper in PDF points (1/72 inch), with 1-inch margins.
PAGE_W, PAGE_H, MARGIN = 612, 792, 72
BODY_SIZE, BODY_LEADING = 11, 15
HEAD_SIZE, HEAD_LEADING = 14, 24
WRAP_CHARS = 86  # fits 468 pt of Helvetica 11 for ordinary English text

# Each page is a list of ("h", heading) and ("p", paragraph) blocks.
# Plain ASCII only: the built-in PDF fonts use a Latin-1 style encoding.
PAGES: list[list[tuple[str, str]]] = [
    [
        ("h", "Photosynthesis Study Notes - 1. Overview"),
        (
            "p",
            "Photosynthesis is the process by which plants, algae and cyanobacteria convert "
            "light energy into chemical energy stored in sugar. Organisms that make their own "
            "food this way are called autotrophs; animals and fungi, which must eat other "
            "organisms, are heterotrophs. Almost every food chain on land starts with "
            "photosynthesis.",
        ),
        (
            "p",
            "The overall balanced equation is: 6 CO2 + 6 H2O + light energy -> C6H12O6 + 6 O2. "
            "In words, six molecules of carbon dioxide and six molecules of water, powered by "
            "light, produce one molecule of glucose and six molecules of oxygen.",
        ),
        (
            "p",
            "The oxygen given off comes from water, not from carbon dioxide. Samuel Ruben and "
            "Martin Kamen showed this in 1941 by giving plants water labelled with the heavy "
            "isotope oxygen-18: the labelled oxygen appeared in the O2 the plants released.",
        ),
        (
            "p",
            "Early history. In the 1640s Jan van Helmont grew a willow tree in a pot of weighed "
            "soil for five years. The tree gained about 74 kg while the soil lost only about "
            "57 grams, so he concluded the plant's mass did not come from the soil (he wrongly "
            "credited water alone). In 1771 Joseph Priestley found that a sprig of mint could "
            "restore air in which a candle had burned out, and in 1779 Jan Ingenhousz showed "
            "that plants restore air only when their green parts are in light.",
        ),
        (
            "p",
            "Photosynthesis happens in two linked stages. The light-dependent reactions take "
            "place in the thylakoid membranes and turn light energy into ATP and NADPH. The "
            "Calvin cycle takes place in the stroma and uses that ATP and NADPH to build sugar "
            "from carbon dioxide.",
        ),
    ],
    [
        ("h", "2. The Chloroplast and Its Pigments"),
        (
            "p",
            "Photosynthesis in plants takes place in chloroplasts, found mostly in the mesophyll "
            "cells inside a leaf. A typical mesophyll cell holds about 30 to 40 chloroplasts. "
            "Each chloroplast is wrapped in a double membrane called the envelope. Inside is a "
            "thick fluid, the stroma, and a system of flattened membrane sacs called thylakoids. "
            "Thylakoids are stacked into columns called grana (singular: granum), and the "
            "stacks are linked by unstacked membranes called stroma lamellae.",
        ),
        (
            "p",
            "Chloroplasts contain their own circular DNA and their own ribosomes. This is key "
            "evidence for the endosymbiotic theory: chloroplasts descend from cyanobacteria that "
            "were engulfed by an ancestral eukaryotic cell more than a billion years ago.",
        ),
        (
            "p",
            "Pigments. Chlorophyll a is the main pigment and the only one that can pass energy "
            "directly into the light reactions. Chlorophyll b and the carotenoids are accessory "
            "pigments: they widen the range of light a plant can use and pass the energy on. "
            "Carotenoids, which are yellow and orange, also protect the chloroplast by getting "
            "rid of excess light energy that would otherwise damage chlorophyll.",
        ),
        (
            "p",
            "Chlorophyll absorbs mostly blue light (around 430 to 450 nm) and red light (around "
            "640 to 680 nm). It absorbs little green light and reflects it, which is why leaves "
            "look green. A chlorophyll molecule has a ring-shaped head called a porphyrin ring "
            "with a single magnesium atom at its centre, and a long hydrocarbon tail that "
            "anchors it in the thylakoid membrane.",
        ),
        (
            "p",
            "Action spectrum. In 1883 Theodor Engelmann shone light split by a prism onto a "
            "filament of the alga Cladophora and added aerobic bacteria, which gather where "
            "oxygen is produced. The bacteria crowded around the parts of the alga lit by blue "
            "and red light. This showed that blue and red light drive photosynthesis best, "
            "matching the absorption peaks of chlorophyll.",
        ),
    ],
    [
        ("h", "3. The Light-Dependent Reactions"),
        (
            "p",
            "The light-dependent reactions happen in the thylakoid membranes. They use two "
            "light-harvesting complexes called photosystems. Photosystem II (reaction centre "
            "P680) acts first and Photosystem I (reaction centre P700) acts second. They are "
            "numbered in the order they were discovered, not the order in which they work.",
        ),
        (
            "p",
            "Linear electron flow, step by step. (1) Light energy excites electrons in P680. "
            "(2) To replace them, an enzyme complex splits water: 2 H2O -> 4 H+ + 4 electrons "
            "+ O2. This splitting of water by light is called photolysis, and it is the source "
            "of the oxygen plants release. (3) The excited electrons pass down an electron "
            "transport chain (plastoquinone, the cytochrome b6f complex, then plastocyanin) to "
            "Photosystem I. As they move, their energy pumps hydrogen ions (H+) into the "
            "thylakoid space. (4) Light re-excites the electrons at P700, and they pass through "
            "ferredoxin to the enzyme NADP+ reductase, which uses them to make NADPH.",
        ),
        (
            "p",
            "Making ATP. The pumped hydrogen ions build up inside the thylakoid space and can "
            "only flow back to the stroma through ATP synthase. Their flow turns this enzyme, "
            "which joins ADP and phosphate into ATP. Making ATP from an ion gradient is called "
            "chemiosmosis; in chloroplasts the process is called photophosphorylation.",
        ),
        (
            "p",
            "Products. The light reactions produce ATP and NADPH, which carry energy and "
            "electrons to the Calvin cycle, and oxygen, which is released as a by-product.",
        ),
        (
            "p",
            "Cyclic electron flow. Sometimes electrons from Photosystem I loop back to the "
            "cytochrome complex instead of making NADPH. This cyclic flow uses only Photosystem "
            "I and makes extra ATP but no NADPH and no oxygen. Plants need it because the "
            "Calvin cycle uses more ATP than NADPH (3 ATP for every 2 NADPH).",
        ),
    ],
    [
        ("h", "4. The Calvin Cycle"),
        (
            "p",
            "The Calvin cycle takes place in the stroma and builds sugar from carbon dioxide "
            "using the ATP and NADPH made by the light reactions. It was worked out by Melvin "
            "Calvin, Andrew Benson and James Bassham, who fed radioactive carbon-14 to the alga "
            "Chlorella and traced where it went. Calvin received the 1961 Nobel Prize in "
            "Chemistry for this work.",
        ),
        (
            "p",
            "It is often called the C3 pathway because the first stable product of carbon "
            "fixation is a three-carbon molecule, 3-phosphoglycerate (3-PGA). Plants that rely "
            "on it alone, such as wheat, rice and soybeans, are called C3 plants.",
        ),
        (
            "p",
            "The cycle has three phases. Phase 1, carbon fixation: the enzyme RuBisCO attaches "
            "a CO2 molecule to ribulose bisphosphate (RuBP), a five-carbon sugar. The unstable "
            "six-carbon product splits at once into two molecules of 3-PGA. Phase 2, reduction: "
            "ATP and NADPH convert 3-PGA into glyceraldehyde 3-phosphate (G3P), a three-carbon "
            "sugar. Phase 3, regeneration: most of the G3P is rearranged, using more ATP, to "
            "rebuild RuBP so the cycle can continue.",
        ),
        (
            "p",
            "Accounting. To release one G3P molecule for the plant to use, the cycle must turn "
            "three times, fixing three CO2 molecules and using 9 ATP and 6 NADPH. One glucose "
            "is built from two G3P, so it takes six turns, 18 ATP and 12 NADPH.",
        ),
        (
            "p",
            "RuBisCO is probably the most abundant protein on Earth. It is also slow, fixing "
            "only a few CO2 molecules per second, so plants make enormous amounts of it. It can "
            "also bind oxygen instead of carbon dioxide (see page 6).",
        ),
        (
            "p",
            "A common misconception: the Calvin cycle is sometimes called the dark reactions, "
            "but it does not run in the dark. Several of its enzymes are switched on by light, "
            "and it depends on fresh ATP and NADPH, so it normally runs during the day.",
        ),
    ],
    [
        ("h", "5. Factors That Limit the Rate of Photosynthesis"),
        (
            "p",
            "The law of limiting factors, put forward by F. F. Blackman in 1905, states that "
            "when a process depends on several factors, its rate is limited by the factor in "
            "shortest supply. Increasing any other factor makes no difference until the "
            "limiting one is raised.",
        ),
        (
            "p",
            "Light intensity. As light gets brighter the rate rises, then levels off at the "
            "light saturation point, where something else has become limiting. In dim light "
            "there is a light compensation point: the intensity at which photosynthesis exactly "
            "balances respiration, so the plant shows no net uptake of CO2 and no net release "
            "of O2.",
        ),
        (
            "p",
            "Carbon dioxide. Air holds only about 0.04 percent CO2 (around 420 parts per "
            "million), and on bright days this is often the limiting factor. Commercial "
            "greenhouse growers therefore raise CO2 to around 1,000 ppm to increase yields.",
        ),
        (
            "p",
            "Temperature. The Calvin cycle is run by enzymes, so its rate roughly doubles with "
            "every 10 degrees C rise up to an optimum, which is around 25 degrees C for many "
            "temperate plants. Above about 40 degrees C the enzymes begin to denature (lose "
            "their shape), and the rate falls sharply.",
        ),
        (
            "p",
            "Water. A shortage of water rarely limits the chemistry directly. Instead, a "
            "water-stressed plant closes its stomata to save water, which also cuts off its "
            "supply of CO2.",
        ),
        (
            "p",
            "Classroom experiment. The rate can be measured by counting the oxygen bubbles "
            "given off by pondweed (Elodea) with a lamp at different distances. Light intensity "
            "follows the inverse square law: doubling the distance from the lamp cuts the "
            "intensity to one quarter.",
        ),
    ],
    [
        ("h", "6. Photorespiration, C4 and CAM Plants"),
        (
            "p",
            "Photorespiration. RuBisCO cannot fully tell CO2 and O2 apart. On hot, dry days a "
            "plant closes its stomata, CO2 inside the leaf runs low and O2 builds up, and "
            "RuBisCO starts fixing oxygen instead. The result is a two-carbon compound that the "
            "plant must break down at a cost: energy is used and already-fixed CO2 is released. "
            "Photorespiration makes no sugar and no ATP, and in some crop plants it wastes as "
            "much as half of the carbon fixed by the Calvin cycle.",
        ),
        (
            "p",
            "C4 plants, such as maize (corn), sugarcane and sorghum, avoid most "
            "photorespiration by separating the two steps in space. In mesophyll cells the "
            "enzyme PEP carboxylase fixes CO2 into a four-carbon compound, oxaloacetate, which "
            "gives these plants their name. PEP carboxylase has a high affinity for CO2 and "
            "does not bind oxygen. The four-carbon compound (often as malate) is moved into "
            "bundle-sheath cells packed around the leaf veins, where CO2 is released at a high "
            "concentration for RuBisCO and the Calvin cycle. This ring of cells around the "
            "veins is called Kranz anatomy.",
        ),
        (
            "p",
            "CAM plants, such as pineapple, cacti and many succulents, separate the steps in "
            "time. CAM stands for crassulacean acid metabolism, after the plant family "
            "Crassulaceae where it was first studied. These plants open their stomata only at "
            "night, when it is cool and less water evaporates, and store the CO2 they fix as "
            "organic acids in their vacuoles. In the day the stomata stay shut to save water, "
            "and the stored CO2 is released to the Calvin cycle.",
        ),
        (
            "p",
            "Summary of the three strategies. C3 plants: one cell type, no special CO2 pump, "
            "best in cool and moist climates. C4 plants: CO2 concentrated in bundle-sheath "
            "cells, best in hot and sunny climates. CAM plants: CO2 taken in at night, best in "
            "deserts and other very dry places.",
        ),
    ],
]


def _escape(text: str) -> str:
    """Escape the three characters that are special inside a PDF string."""
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _page_stream(blocks: list[tuple[str, str]], page_number: int) -> bytes:
    """Draw one page as a PDF content stream, failing loudly if it overflows."""
    ops = ["BT", f"{MARGIN} {PAGE_H - MARGIN} Td"]
    used = 0
    for kind, text in blocks:
        if kind == "h":
            ops += [f"/F2 {HEAD_SIZE} Tf", f"({_escape(text)}) Tj", f"0 -{HEAD_LEADING} Td"]
            used += HEAD_LEADING
            continue
        ops.append(f"/F1 {BODY_SIZE} Tf")
        for line in textwrap.wrap(text, WRAP_CHARS):
            ops += [f"({_escape(line)}) Tj", f"0 -{BODY_LEADING} Td"]
            used += BODY_LEADING
        ops.append(f"0 -{BODY_LEADING // 2} Td")  # paragraph gap
        used += BODY_LEADING // 2
    ops.append("ET")

    available = PAGE_H - 2 * MARGIN
    if used > available:
        raise ValueError(f"page {page_number} overflows: {used} pt of {available} pt")

    footer = f"BT /F1 9 Tf {PAGE_W / 2 - 10} 40 Td (- {page_number} -) Tj ET"
    return ("\n".join(ops) + "\n" + footer).encode("latin-1")


def build_pdf(pages: list[list[tuple[str, str]]]) -> bytes:
    """Assemble a minimal, valid PDF: catalog, page tree, two fonts, pages."""
    objects: list[bytes] = []  # objects[i] is PDF object number i + 1

    def add(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog = add(b"")  # filled in once the page tree exists
    pages_obj = add(b"")
    font_body = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    font_head = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")

    page_ids = []
    for number, blocks in enumerate(pages, start=1):
        stream = _page_stream(blocks, number)
        content = add(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream))
        page_ids.append(
            add(
                (
                    f"<< /Type /Page /Parent {pages_obj} 0 R "
                    f"/MediaBox [0 0 {PAGE_W} {PAGE_H}] /Contents {content} 0 R "
                    f"/Resources << /Font << /F1 {font_body} 0 R /F2 {font_head} 0 R >> >> >>"
                ).encode()
            )
        )

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_obj - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode()
    objects[catalog - 1] = f"<< /Type /Catalog /Pages {pages_obj} 0 R >>".encode()

    # The xref table lists the byte offset of every object; readers use it to
    # jump straight to an object instead of scanning the whole file.
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref_at = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for offset in offsets:
        out += b"%010d 00000 n \n" % offset
    out += b"trailer\n<< /Size %d /Root %d 0 R >>\n" % (len(objects) + 1, catalog)
    out += b"startxref\n%d\n%%%%EOF\n" % xref_at
    return bytes(out)


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_bytes(build_pdf(PAGES))
    print(f"Wrote {OUT_PATH} ({len(PAGES)} pages, {OUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
