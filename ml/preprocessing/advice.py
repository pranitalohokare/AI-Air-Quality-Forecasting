"""Advice text chosen by CPCB AQI category. Fixed rules, not a model output.

Health lines paraphrase CPCB's category health impacts; the actions are general suggestions.
Check the wording against official CPCB material before release.
"""
ADVICE = {
    "Good": ("Little health impact expected.",
             ["Enjoy outdoor activities."],
             ["Keep choosing walking, cycling or public transport."]),
    "Satisfactory": ("Sensitive people may have minor breathing discomfort.",
                     ["Sensitive people should watch for symptoms outdoors."],
                     ["Don't burn waste or leaves."]),
    "Moderate": ("People with asthma, lung or heart disease may have breathing discomfort.",
                 ["Sensitive people should reduce long, hard outdoor activity."],
                 ["Share rides or use public transport.", "Don't burn waste or leaves."]),
    "Poor": ("Most people may have breathing discomfort after long exposure.",
             ["Limit long or hard outdoor activity.",
              "Children, older people and those with illness should take extra care."],
             ["Avoid unnecessary vehicle trips.", "Don't burn waste or leaves."]),
    "Very Poor": ("Long exposure may cause respiratory illness.",
                  ["Avoid hard outdoor activity.", "Sensitive people should stay indoors."],
                  ["Avoid unnecessary vehicle trips.", "Don't burn anything outdoors."]),
    "Severe": ("Healthy people can be affected; those with illness may be seriously affected.",
               ["Stay indoors and avoid outdoor exercise.",
                "Seek medical help if you have trouble breathing."],
               ["Avoid unnecessary vehicle trips.", "Don't burn anything outdoors."]),
}


def advice_for(category):
    """Returns None when there is no AQI, so the app shows no advice."""
    if category is None:
        return None
    health, protect, reduce = ADVICE[category]
    return {"category": category, "health": health,
            "protect_yourself": list(protect), "help_reduce_pollution": list(reduce)}
