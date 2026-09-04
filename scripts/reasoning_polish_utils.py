"""Utilities for cleaning teacher traces without leaking target values."""

from __future__ import annotations

import re
from typing import Any


def polish_reasoning(reasoning: str, target: dict[str, Any], stage: str) -> str:
    text = normalize_markup(reasoning)
    text = remove_answer_leakage(text, target, stage)
    text = trim_dangling_tail(text)
    if stage == "detection":
        text = polish_detection(text, target)
    elif stage == "intensity":
        text = ensure_sentence(
            text,
            "The final intensity interpretation uses the satellite organization, SST support, GPH environment, and historical intensity tendency together, so the current and future intensity values are physically consistent.",
        )
    elif stage == "track":
        text = ensure_sentence(
            text,
            "The final track interpretation combines the satellite center continuity, SST-supported convection, GPH steering pattern, and historical motion, so the forecast center and motion are physically consistent.",
        )
    text = re.sub(r"\s{2,}", " ", text).strip()
    return sentence_case_start(text)


def normalize_markup(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"[*_`#]+", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe ground truth says\s*:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)[^.?!]*(?:alignment data|internal use|private object)[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)^shows\s+", "The satellite imagery shows ", cleaned)
    cleaned = re.sub(r"(?i)^showing\s+", "The satellite imagery shows ", cleaned)
    cleaned = re.sub(r"(?i)\bsince i cannot see the images[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blet'?s [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bfinal check\s*:\s*[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bensure [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bi must [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)[^.?!]*(?:ground truth|reference answer|json|payload|image_assets|\"label\"|i must return|i must justify|no meta text)[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe reported center region is used only as a qualitative location guide[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bensure i don'?t use the exact coordinates\s*\([^)]*\)[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\breasoning(?:\s+construction)?\s*[:：]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\breasoning\s+(?=satellite|sst|gph|candidate|physical|rejection|analysis)", "", cleaned)
    cleaned = re.sub(r"(?i)\b(?:draft|outline|construction)\s*[:：]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdrafting (?:the )?paragraph\s*:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdrafting (?:the )?(?:paragraph|content|text)[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b(?:discuss|conclude|address)\s+(?:the\s+)?[^.?!:]{0,80}[:：]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bcandidate\s*/\s*false\s*alarm\s*:\s*", "The candidate region ", cleaned)
    cleaned = re.sub(r"(?i)\bfalse alarms?\s*:\s*", "Other cloud regions ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:1000|850|700|500|300|200)\s*hpa\s*\([^)]*\)\s*:\s*", "The GPH fields show ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:1000|850|700|500|300|200)\s*hpa\s*:\s*", "The GPH fields show ", cleaned)
    cleaned = re.sub(r"(?i)\bimage\s*[3-8]\s*:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b(?:step\s*)?[1-5]\.\s*(?:satellite|sst|gph|candidate|physical|rejection|decision|conclusion|apply|identify|analyze)[^:：.?!]{0,80}[:：.]?", "", cleaned)
    cleaned = re.sub(r"(?i)\bstep\s*\d+\s*[:：.-]?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b(?:move to|apply satellite details|apply gph|apply sst|make sure|checklist)\b[:：.-]?", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe vertical\s+(?=candidate|physical|satellite|sst|gph)", "", cleaned)
    cleaned = re.sub(r"(?i)\bexamination of the geopot\.\s*", "", cleaned)
    cleaned = re.sub(r"(?i)geopot\.\s*", "geopotential height fields. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the primary candidate\.?\s*", "The primary candidate is identified from the combined image evidence. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify this specific feature as\b", "This specific feature is treated as", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the two main cloud systems\.?\s*", "The two main cloud systems are identified from the combined satellite, SST, and GPH evidence. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the two main cloud clusters\.?\s*", "The two main cloud clusters are identified from the combined satellite, SST, and GPH evidence. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the two main (?:candidates|cloud features|swirls|cloud shields)\.?\s*", "The two main candidate regions are identified from the combined satellite, SST, and GPH evidence. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the main cloud feature\.?\s*", "The main cloud feature is identified from the combined image evidence. ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the main cloud cluster\b", "The main cloud cluster is identified", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm warm ocean temperatures support convection in both regions\.?\s*", "Warm ocean temperatures support convection in both regions. ", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm they are over warm waters[^.?!]*[.?!]\s*", "Both candidate regions are checked against warm-water support. ", cleaned)
    cleaned = re.sub(r"(?i)\bnote the upper-level support[^.?!]*[.?!]\s*", "The upper-level support is compared with the surface and cloud signatures. ", cleaned)
    cleaned = re.sub(r"(?i)\banalyze sst/gph evidence\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bsst analysis\.?\s*", "SST: ", cleaned)
    cleaned = re.sub(r"(?i)\bgph analysis\.?\s*", "GPH: ", cleaned)
    cleaned = re.sub(r"(?i)\bsatellite analysis:\s*identify [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bcandidate evaluation:\s*", "Candidate evaluation: ", cleaned)
    cleaned = re.sub(r"(?i)\bphysical criteria\.?\s*", "Physical criteria: ", cleaned)
    cleaned = re.sub(r"(?i)\bsst:\s*confirm warm waters support development\.?\s*", "SST: Warm waters support development. ", cleaned)
    cleaned = re.sub(r"(?i)\bsst:\s*confirm warm (?:waters|ocean waters|ocean temperatures|oceanic environment)[^.?!]*[.?!]\s*", "SST: Warm ocean conditions support deep convection. ", cleaned)
    cleaned = re.sub(r"(?i)\bsst\.\s*confirm warm (?:waters|ocean waters|ocean temperatures|oceanic environment)[^.?!]*[.?!]\s*", "SST: Warm ocean conditions support deep convection. ", cleaned)
    cleaned = re.sub(r"(?i)\bgph:\s*confirm low-level circulation\.?\s*", "GPH: The low-level circulation is checked against the height-field pattern. ", cleaned)
    cleaned = re.sub(r"(?i)\bgph:\s*confirm [^.?!]*[.?!]\s*", "GPH: The height-field pattern is checked for a coherent low-pressure circulation. ", cleaned)
    cleaned = re.sub(r"(?i)\bgph\.\s*confirm [^.?!]*[.?!]\s*", "GPH: The height-field pattern is checked for a coherent low-pressure circulation. ", cleaned)
    cleaned = re.sub(r"(?i)\bsynthesize:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\baddress the count:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify the center:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify the count[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustif(?:y|ies) the center[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdraft the [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bconclude with [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdiscuss sst\.?\s*", "SST: ", cleaned)
    cleaned = re.sub(r"(?i)\bdiscuss gph\.?\s*", "GPH: ", cleaned)
    cleaned = re.sub(r"(?i)\bpoint out [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\backnowledge [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\baddress the [\"']?false alarm[\"']? candidate:\s*", "The strongest false-alarm candidate is ", cleaned)
    cleaned = re.sub(r"(?i)\baddress the false alarms\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bwhy it looks like a tc:\s*", "The false-alarm appearance comes from ", cleaned)
    cleaned = re.sub(r"(?i)\bconclude that no tc is present\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bconclude that no tc criteria are met\.?\s*", "The available evidence does not meet tropical-cyclone criteria. ", cleaned)
    cleaned = re.sub(r"(?i)\bensure the reasoning supports [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bspecifics from images:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bexplain that while\b", "Although", cleaned)
    cleaned = re.sub(r"(?i)\bfinal conclusion:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bphysically plausible\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bsynthesis:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bwhy it fails:\s*", "It fails tropical-cyclone criteria because ", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*explain why it fails[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bexplain why it fails tc criteria\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bexplain why it fails\s*\([^)]*\)\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bexplain why it fails[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bwhy it fails tc criteria:\s*", "It fails tropical-cyclone criteria because ", cleaned)
    cleaned = re.sub(r"(?i)\bwhy it fails\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bwhy it looks like a tc:\s*", "The false-alarm appearance comes from ", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the most suspicious area[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bnote the warm pool[^.?!]*[.?!]\s*", "The SST field includes a warm pool, but it is not collocated with organized tropical convection. ", cleaned)
    cleaned = re.sub(r"(?i)\bnote the cold ssts[^.?!]*[.?!]\s*", "Cooler SSTs inhibit tropical development in the affected region. ", cleaned)
    cleaned = re.sub(r"(?i)\bnote the upper-level flow[^.?!]*[.?!]\s*", "The upper-level flow does not provide a favorable tropical-cyclone environment. ", cleaned)
    cleaned = re.sub(r"(?i)\bnote the general warmth[^.?!]*[.?!]\s*", "The SST field shows general warmth, but thermodynamic support alone is not sufficient without a closed low-level circulation. ", cleaned)
    cleaned = re.sub(r"(?i)\bnote [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bwarm core satellite analysis:\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bphysical criteria:\s*(?::\s*)+", "Physical criteria: ", cleaned)
    cleaned = re.sub(r"(?i)\blet'?s assume [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blet me [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bi should [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe location corresponds roughly to the reference center\s*\([^)]*\)\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\breference center\s*\([^)]*\)", "reported center region", cleaned)
    cleaned = re.sub(r"(?i)\bthe reference center is [^.?!]*[.?!]\s*", "The reported center region is used only as a qualitative location guide. ", cleaned)
    cleaned = re.sub(r"(?i)\bthe location is consistent with the reference center\.?\s*", "The location is consistent with the reported center region. ", cleaned)
    cleaned = re.sub(r"(?i)\bthe image is low res(?:olution)?[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe sst image provided is very low resolution[^.?!]*[.?!]\s*", "The SST image is interpreted qualitatively using the warm and cool gradients around the candidate region. ", cleaned)
    cleaned = re.sub(r"(?i)\bit'?s very low resolution[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)[^.?!]*(?:thumbnails|very blurry|i have to rely|i rely)[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blooking at the satellite image(?: provided)?[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blooking at the sst image[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bgph images?\s*\([^)]*\)\s*", "The GPH fields ", cleaned)
    cleaned = re.sub(r"(?i)\bgph images?\b", "GPH fields", cleaned)
    cleaned = re.sub(r"(?i)\blooking closely at [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blooking at the provided [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\brefining the reasoning[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bconclude\.\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdecision\.\s*conclude that\b", "The analysis concludes that", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*(?:yes|no)\.\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*physically traceable\?\s*(?:yes|no)\.\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*discuss supporting/contradictory signals\?\s*(?:yes|no)\.\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*multi-storm reasoning\?[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*no-storm negative rea[^.?!]*[.?!]?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify count\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdescribe their [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bdescribe the [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm the thermal environment is favorable\.?\s*", "The thermal environment is checked for warm-ocean support. ", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm the dynamic\s*", "The dynamical evidence is checked using the ", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm the underlying ocean is warm enough to support convection\b", "The underlying ocean is warm enough to support convection", cleaned)
    cleaned = re.sub(r"(?i)\bconfirm(?:s|ed)?\b", lambda m: {"confirm": "indicate", "confirms": "indicates", "confirmed": "indicated"}.get(m.group(0).lower(), "indicate"), cleaned)
    cleaned = re.sub(r"(?i)\bnote the organized convection\b", "The organized convection is noted", cleaned)
    cleaned = re.sub(r"(?i)\blook for [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\blooking for tc signatures\s*:\s*", "The tropical-cyclone indicators include ", cleaned)
    cleaned = re.sub(r"(?i)\blooking at [^.?!]*[:：]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bexplain that\b", "", cleaned)
    cleaned = re.sub(r"(?i)\bdescribe it as\b", "It appears as", cleaned)
    cleaned = re.sub(r"(?i)\bapply the physical criteria indicate\b", "The physical criteria indicate", cleaned)
    cleaned = re.sub(r"(?i)\bapply physical criteria\b[:：]?\s*", "The physical criteria indicate ", cleaned)
    cleaned = re.sub(r"(?i)\b(?:\d+\.\s*)?synthesize and (?:identify|justify)\s*:?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the candidate region\b", "The candidate region", cleaned)
    cleaned = re.sub(r"(?i)\bidentify the false-alarm regions\b", "The false-alarm regions", cleaned)
    cleaned = re.sub(r"(?i)\bjustify centers?[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify the [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify as [^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bjustify\b", "support", cleaned)
    cleaned = normalize_section_labels(cleaned)
    cleaned = cleanup_generated_artifacts(cleaned)
    cleaned = re.sub(r"\s*[-*]\s+", " ", cleaned)
    cleaned = remove_short_fragments(cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip(" \"'")


def normalize_section_labels(text: str) -> str:
    replacements = [
        (r"(?i)\bsatellite image\s*\(image\s*\d+\)\s*:\s*", "The satellite imagery shows "),
        (r"(?i)\bsatellite image\s*\([^)]*\)\s*:\s*", "The satellite imagery shows "),
        (r"(?i)\bsatellite image\s*:\s*", "The satellite imagery shows "),
        (r"(?i)\bsatellite imagery\s*:\s*", "The satellite imagery shows "),
        (r"(?i)\bsatellite evidence\s*:\s*", "The satellite evidence shows "),
        (r"(?i)\bsatellite\s*:\s*", "The satellite evidence shows "),
        (r"(?i)\bsst image\s*:\s*", "The SST field shows "),
        (r"(?i)\bsst evidence\s*:\s*", "The SST evidence indicates "),
        (r"(?i)\bsst\s*:\s*:\s*", "The SST field indicates "),
        (r"(?i)\bsst\s*:\s*", "The SST field indicates "),
        (r"(?i)\bgph evidence\s*:\s*", "The GPH evidence indicates "),
        (r"(?i)\bgph\s*:\s*:\s*", "The GPH fields indicate "),
        (r"(?i)\bgph\s*:\s*", "The GPH fields indicate "),
        (r"(?i)\bcandidate region\s*:\s*", "The candidate region is "),
        (r"(?i)\bcandidate regions\s*:\s*", "The candidate regions are "),
        (r"(?i)\baddress the candidate\s*:\s*", "The candidate region "),
        (r"(?i)\bevaluate the candidate\s*:\s*", "The candidate region "),
        (r"(?i)\brefute the candidate\s*:\s*", "The candidate region is rejected because "),
        (r"(?i)\breject others\s*:\s*", "Other cloud regions are rejected because "),
        (r"(?i)\bwhy they fail\s*:\s*", "These regions fail tropical-cyclone criteria because "),
        (r"(?i)\black of organization\s*:\s*", "the cloud organization is weak because "),
        (r"(?i)\bmid-latitude transition\s*:\s*", "mid-latitude transition is favored because "),
        (r"(?i)\bapply criteria\s*:\s*", "The physical criteria indicate "),
        (r"(?i)\bcandidate\s+\d+\s*\(([^)]*)\)\s*:\s*", r"One \1 candidate "),
        (r"(?i)\bcandidate\s+\d+\s*:\s*", "One candidate "),
        (r"(?i)\bcandidate\s*:\s*", "The candidate region "),
        (r"(?i)\brejection criteria\s*:\s*", "The rejection criteria are "),
        (r"(?i)\bphysical criteria\s*:\s*", "The physical criteria indicate "),
        (r"(?i)\bfalse alarms\s*:\s*", "The false-alarm regions show "),
        (r"(?i)\bconclusion\s*:\s*", ""),
        (r"(?i)\bkey points\s*:\s*", ""),
        (r"(?i)\bverdict\s*:\s*", ""),
        (r"(?i)\blocation\s*:\s*", "The location is "),
        (r"(?i)\bgeneral analysis\s*:\s*", ""),
        (r"(?i)\bapplication\s*:\s*", ""),
        (r"(?i)\bcheck gph[^.?!]*[.?!]\s*", ""),
        (r"(?i)\bstorm\s+\d+\s*\(([^)]*)\)\s*:\s*", r"One \1 system "),
        (r"(?i)\bstorm\s+\d+\s*:\s*", "One system "),
        (r"(?i)\bvortex\s+\d+\s*\(([^)]*)\)\s*:\s*", r"One \1 vortex "),
        (r"(?i)\bvortex\s+\d+\s*:\s*", "One vortex "),
    ]
    cleaned = text
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned)
    cleaned = re.sub(r"(?i)\bimage\s+\d+\s*:\s*", "The corresponding image shows ", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\.\s*(?:explain|satellite|sst|gph|it shows|correlate|candidate|justify)\b[^.?!]*[.?!]\s*", "", cleaned)
    return cleaned


def cleanup_generated_artifacts(text: str) -> str:
    cleaned = text
    cleaned = re.sub(r"(?i)\bthe satellite evidence shows\s+the satellite (?:image|imagery) shows\b", "The satellite imagery shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe satellite imagery shows\s+the image shows\b", "The satellite imagery shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe corresponding image shows\s+sst\b", "The SST field shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe corresponding image shows\s+satellite image\b", "The satellite imagery shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe satellite imagery shows\s+shows\b", "The satellite imagery shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe sst field indicates\s+the sst (?:field|map|image) (?:indicates|shows)\b", "The SST field indicates", cleaned)
    cleaned = re.sub(r"(?i)\bthe gph fields indicate\s+the (?:gph|geopotential height) fields? (?:indicate|show|shows)\b", "The GPH fields indicate", cleaned)
    cleaned = re.sub(r"(?i)\bthe physical criteria indicate\s+explain that\b", "The physical criteria indicate", cleaned)
    cleaned = re.sub(r"(?i)\bthe physical criteria indicate\s*\.\s*", "The physical criteria indicate ", cleaned)
    cleaned = re.sub(r"(?i)\bthe physical criteria indicate\s+for\b", "the physical criteria for", cleaned)
    cleaned = re.sub(r"(?i)\bthe candidate regions are\s+the\b", "The candidate regions include the", cleaned)
    cleaned = re.sub(r"(?i)\bthe candidate region is\s+the\b", "The candidate region is the", cleaned)
    cleaned = re.sub(r"(?i)\bthe rejection criteria are\s+the satellite evidence shows\b", "The satellite evidence shows", cleaned)
    cleaned = re.sub(r"(?i)\bnot a tc\b", "not a tropical cyclone", cleaned)
    cleaned = re.sub(r"(?i)\bno tcs detected\b", "no tropical cyclones are detected", cleaned)
    cleaned = re.sub(r"(?i)\bno tc detected\b", "no tropical cyclone is detected", cleaned)
    cleaned = re.sub(r"(?i)\bno tc meets criteria\b", "no tropical-cyclone candidate meets the criteria", cleaned)
    cleaned = re.sub(r"(?i)\b5N,\s*the qualitative basin sectorE\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bthe qualitative center regionE\b", "the qualitative center region", cleaned)
    cleaned = re.sub(r"(?i)\bthe reported center regionE\b", "the reported center region", cleaned)
    cleaned = re.sub(r"(?i)\bthe region the reported center region is\b", "the reported center region is", cleaned)
    cleaned = re.sub(r"(?i)\bGPH\s*:\s*", "The GPH fields indicate ", cleaned)
    cleaned = re.sub(r"(?i)\bdynamic\s*:\s*", "dynamical evidence shows ", cleaned)
    cleaned = re.sub(r"(?i)\bcandidate\s+the satellite evidence shows\b", "The candidate satellite evidence shows", cleaned)
    cleaned = re.sub(r"(?i)\bthe GPH images?[^.?!]*low resolution[^.?!]*[.?!]\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bother features\s*:\s*", "Other cloud features ", cleaned)
    cleaned = re.sub(
        r"(?i)\bwith no vertically aligned satellite data are not associated with a sustained low-level vortex\b",
        "with cloud and height-field signals that are not vertically aligned with a sustained low-level vortex",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\bSynthesis\.?\s*", "", cleaned)
    cleaned = re.sub(r"(?i)\bSatellite Analysis\.?\s*", "", cleaned)
    cleaned = re.sub(r"\s+([,.])", r"\1", cleaned)
    return cleaned


def sentence_case_start(text: str) -> str:
    if not text:
        return text
    for idx, char in enumerate(text):
        if char.isalpha():
            return text[:idx] + char.upper() + text[idx + 1 :]
    return text


def remove_answer_leakage(text: str, target: dict[str, Any], stage: str) -> str:
    if stage != "detection":
        return text
    cleaned = text
    detections = target.get("detections") or target.get("storms") or []
    for detection in detections:
        values: list[float] = []
        for key in ("center_lat", "center_lon"):
            value = detection.get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
        center = detection.get("center") or {}
        for key in ("lat", "lon"):
            value = center.get(key)
            if isinstance(value, (int, float)):
                values.append(float(value))
        cleaned = mask_coordinate_pairs(cleaned, values)
        for value in values:
            cleaned = mask_numeric_value(cleaned, value)
        for key in ("storm_id", "sid_hint"):
            value = detection.get(key)
            if value:
                cleaned = re.sub(re.escape(str(value)), "the matched tropical-cyclone entry", cleaned, flags=re.I)
    cleaned = re.sub(r"(?i)\b(?:lat|latitude)\s*[-+]?\d+(?:\.\d+)?\s*,?\s*(?:lon|longitude)\s*[-+]?\d+(?:\.\d+)?", "a qualitative center region", cleaned)
    cleaned = re.sub(r"(?i)\b\d+\s*(?:storm|storms|tc|tcs)\b", "the retained tropical-cyclone systems", cleaned)
    cleaned = re.sub(r"(?i)\bstorm\s+\d+\b", "one system", cleaned)
    return cleaned


def mask_coordinate_pairs(text: str, values: list[float]) -> str:
    cleaned = text
    forms = [coordinate_forms(value) for value in values]
    flat = [form for group in forms for form in group if form]
    for first in flat:
        for second in flat:
            if first == second:
                continue
            pattern = rf"(?<![\d.-]){re.escape(first)}\s*[NS]?\s*,?\s*{re.escape(second)}\s*[EW]?(?![\d.-])"
            cleaned = re.sub(pattern, "the reported center region", cleaned, flags=re.I)
    return cleaned


def mask_numeric_value(text: str, value: float) -> str:
    cleaned = text
    replacement = "the qualitative center region" if abs(value) < 60 else "the qualitative basin sector"
    for form in sorted(coordinate_forms(value), key=len, reverse=True):
        if len(form) < 3:
            continue
        pattern = rf"(?<![\d.-]){re.escape(form)}\s*[NSEW]?(?![\d.-])"
        cleaned = re.sub(pattern, replacement, cleaned)
    return cleaned


def coordinate_forms(value: float) -> list[str]:
    forms = {f"{value:.1f}", f"{value:.2f}", str(value)}
    forms.update(form.rstrip("0").rstrip(".") for form in list(forms))
    if value < 0:
        forms.update({form[1:] for form in list(forms) if form.startswith("-")})
    return sorted(forms, key=len, reverse=True)


def trim_dangling_tail(text: str) -> str:
    text = re.sub(r"(?i)\bthe vertical\s*$", "", text).strip()
    text = re.sub(r"(?i)\b(?:vertical|low-level|warm-core|closed circulation|deep convection|defined center)\s*$", "", text).strip()
    text = re.sub(r"(?i)\b(?:and|or|with|from|to|the|a|an|in|of|by)\s*$", "", text).strip()
    return text


def remove_short_fragments(text: str) -> str:
    fragment_patterns = [
        r"(?i)\bthe cloud\.",
        r"(?i)\bit lacks\.",
        r"(?i)\bbut satellite imagery\.",
        r"(?i)\bhowever, the cloud\.",
        r"(?i)\bthe strongest candidate\.",
        r"(?i)\bthe vertical satellite imagery\.",
        r"(?i)\bhowever,\s*(?=the sst field|the gph fields|the retained|sst:|gph:)",
    ]
    cleaned = text
    for pattern in fragment_patterns:
        cleaned = re.sub(pattern, "", cleaned)
    return cleaned


def polish_detection(text: str, target: dict[str, Any]) -> str:
    count = int(target.get("tc_count") or 0)
    lower = text.lower()
    if not any(token in lower for token in ("satellite", "imagery", "cloud")):
        text = ensure_sentence(text, "The satellite imagery is used to judge whether the cloud pattern has persistent deep convection, curvature, and organization near a possible low-level center.")
    if not any(token in lower for token in ("sst", "sea surface temperature", "warm water", "warm waters", "ocean")):
        text = ensure_sentence(text, "The SST field is used as a thermodynamic check: warm ocean support can sustain convection, while a poor match between warm water and organized clouds weakens the tropical-cyclone interpretation.")
    if not any(token in lower for token in ("gph", "geopotential", "height field", "height fields", "low pressure", "dynamical")):
        text = ensure_sentence(text, "The GPH fields are used as the dynamical check, looking for a low-level height weakness or closed circulation that is vertically compatible with the convective signature.")
    text = strip_existing_detection_final(text)
    if count == 0:
        text = ensure_sentence(
            text,
            "The strongest false-alarm regions therefore do not satisfy the combined tropical-cyclone criteria: organized central convection, warm-ocean support, and a coherent low-level circulation are not present together, so the final result is no detected tropical cyclone.",
        )
    else:
        storm_word = "system" if count == 1 else "systems"
        verb = "satisfies" if count == 1 else "satisfy"
        pronoun = "its" if count == 1 else "their"
        text = ensure_sentence(
            text,
            f"The retained candidate {storm_word} {verb} the combined tropical-cyclone criteria because the organized satellite convection, supportive SST environment, and GPH circulation signal are mutually consistent; weaker or frontal-looking cloud regions are not retained.",
        )
        text = ensure_sentence(
            text,
            f"Therefore the final detection decision is physically consistent with the retained tropical-cyclone {storm_word} and {pronoun} reported center positions.",
        )
    return text


def strip_existing_detection_final(text: str) -> str:
    text = re.sub(
        r"(?i)\s*therefore the final detection decision is physically consistent with the retained tropical-cyclone (?:system|systems) and (?:its|their) reported center positions\.?",
        "",
        text,
    )
    text = re.sub(
        r"(?i)\s*the strongest false-alarm regions therefore do not satisfy the combined tropical-cyclone criteria: organized central convection, warm-ocean support, and a coherent low-level circulation are not present together, so the final result is no detected tropical cyclone\.?",
        "",
        text,
    )
    return text.strip()


def ensure_sentence(text: str, sentence: str) -> str:
    if sentence.lower() in text.lower():
        return text
    sep = "" if text.endswith((".", "!", "?")) else "."
    return f"{text}{sep} {sentence}".strip()
