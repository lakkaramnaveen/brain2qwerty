import mne

# MEGIN/Elekta VectorView 306-channel groupings shipped with MNE. These are
# sensor-level approximations of cortical regions: MEG fields spread across
# neighbouring sensors, so a region preset reduces, not eliminates, signal from
# the excluded cortex (a source-space analysis would be needed for that).
REGIONS = {
    # Sensors over central/sensorimotor cortex (M1, S1, SMA) ~ vertex + parietal.
    "motor": ["Vertex", "Left-parietal", "Right-parietal"],
    # Everything except the sensorimotor sensors above.
    "no_motor": [
        "Left-temporal",
        "Right-temporal",
        "Left-frontal",
        "Right-frontal",
        "Left-occipital",
        "Right-occipital",
    ],
    # Classic left-hemisphere language network (Broca: inferior frontal;
    # Wernicke: posterior superior temporal).
    "language": ["Left-temporal", "Left-frontal"],
}


def region_channels(region: str) -> list[str]:
    """MEG channel names (FIF style, e.g. ``MEG0111``) for a region preset."""
    if region not in REGIONS:
        raise ValueError(f"Unknown sensor region {region!r}; choose from {list(REGIONS)}")
    names: list[str] = []
    for sel in REGIONS[region]:
        names += [n.replace(" ", "") for n in mne.read_vectorview_selection(sel)]
    if region == "no_motor":  # parietal/vertex groups overlap others at borders
        motor = set(region_channels("motor"))
        names = [n for n in names if n not in motor]
    return sorted(set(names))
