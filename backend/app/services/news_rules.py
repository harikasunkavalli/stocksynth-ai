"""Transparent ASSUMPTIONS used to turn a news item into a demand scenario.

Nothing here is learned from sales. No dataset in this project pairs news with sales,
so each effect is a stated assumption (-1 = strong decrease, +1 = strong increase),
scaled later by how much that category's real sales normally vary.
"""
from __future__ import annotations

import re

TOPICS = {
    "inflation": "Inflation", "economy": "Economic changes", "weather": "Weather disruptions",
    "supply_chain": "Supply chain disruptions", "product_launch": "Product launches",
    "festival": "Festivals and holidays", "transport": "Transportation disruptions",
    "consumer_trend": "Consumer trends", "general_retail": "General retail news",
}

# Census category code -> words that show the story is about that category.
CATEGORY_TERMS: dict[str, str] = {
    "441": r"cars?|vehicles?|auto(?:mobile|motive)?s?|trucks?|carmakers?|suvs?|tires?|dealerships?",
    "4423X": r"furniture|sofas?|electronics?|appliances?|televisions?|laptops?|tablets?|smartphones?|phones?|consoles?|cameras?|chips?|semiconductors?|headsets?|washing machines?|home office|wearables?",
    "444": r"gardening|gardens?|building materials?|hardware|lumber|timber|paint|home improvement|generators?|heaters?|roofs?",
    "445": r"grocer(?:y|ies)|foods?|supermarkets?|eggs?|milk|dairy|meat|bread|fruits?|vegetables?|chocolate|candy|sweets|snacks?|beer|wine|drinks?|water bottles?|crops?|sugar|cocoa|cooking oil|infant formula|confectionery",
    "446": r"pharmac(?:y|ies)|medicines?|drugs?|vitamins?|supplements?|skincare|cosmetics?|beauty|masks?|flu|health(?:care)?|smoke",
    "447": r"gasoline|petrol|diesel|fuel|oil prices?|crude|gas prices?|pump prices?",
    "448": r"clothing|clothes|apparel|fashion|shoes?|sneakers?|coats?|jewell?e?ry|dress(?:es)?|cotton|gold",
    "451": r"sports?(?:wear)?|toys?|hobb(?:y|ies)|bikes?|bicycles?|cycling|fitness|books?|novels?|games?|gaming|vinyl|camping|world cup|olympics?",
    "452": r"department stores?|discount (?:chain|store)s?|warehouse clubs?|household staples|essentials|stock(?:ing)? up|own brand|store brands?|malls?|batteries|party supplies|gifts?",
    "454": r"online|e-?commerce|parcels?|cyber monday|marketplaces?|web sales|last mile",
    "722": r"restaurants?|cafes?|coffee chain|eating out|dining|takeaways?|bars|pubs|fast food",
}
_CATEGORY = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in CATEGORY_TERMS.items()}

# Assumed effect per topic when the story describes the topic's usual (adverse or active) event.
TOPIC_EFFECTS: dict[str, dict[str, float]] = {
    "inflation": {"441": -.5, "4423X": -.6, "444": -.4, "445": -.2, "447": -.2, "448": -.5,
                  "451": -.5, "452": .2, "454": -.2, "722": -.5},
    "economy": {"441": -.6, "4423X": -.6, "444": -.4, "448": -.4, "451": -.4, "452": -.1,
                "454": -.2, "722": -.5},
    "weather": {"441": -.3, "444": .5, "445": .4, "448": -.3, "452": .3, "454": .2, "722": -.6},
    "supply_chain": {"441": -.6, "4423X": -.5, "444": -.3, "445": -.2, "446": -.2, "448": -.3,
                     "451": -.3, "452": -.2, "454": -.2},
    "product_launch": {},
    "festival": {"4423X": .4, "445": .5, "446": .2, "448": .5, "451": .5, "452": .5, "454": .6, "722": .4},
    "transport": {"445": -.2, "447": -.2, "448": -.2, "452": -.3, "454": -.5, "722": -.2},
    "consumer_trend": {},
    "general_retail": {},
}
DIRECT_EFFECT = {"product_launch": .6, "consumer_trend": .5}

# Words showing the event is easing or reversing (flips inflation/economy/supply/transport/weather).
RELIEF = re.compile(
    r"\b(?:eas(?:e|es|ed|ing)|cool(?:s|ed|ing)?|slow(?:s|ed|ing)? for|recover(?:s|ed|y|ing)?|rebound(?:s|ed)?|"
    r"reopen(?:s|ed)?|improv(?:e|es|ed|ing)|returns? to (?:normal|target)|resolved|deal reached|reach a deal|"
    r"end (?:of )?(?:the |their )?strike|cut(?:s)? (?:interest )?rates?|rate cut|tax cuts?|stimulus|"
    r"falls? to (?:its|the) lowest|prices? (?:fall|falls|drop|drops|ease)|grows? faster|growth outlook|"
    r"reduce import duties|mild)\b", re.I)
# Words showing an otherwise positive event is weak (flips festival/launch/trend).
WEAKNESS = re.compile(
    r"\b(?:weak|disappoint(?:s|ed|ing)?|recall(?:s|ed)?|delay(?:s|ed)?|cancel(?:s|led|ed)?|cut(?:s)? back|"
    r"turn(?:s|ing)? away|declin(?:e|es|ed|ing)|slump(?:s|ed)?|fewer|reduces?|lower|avoid|boycott(?:s|ed)?|prefer experiences)\b", re.I)
INTENSE = re.compile(
    r"\b(?:record|surge(?:s|d)?|soar(?:s|ed|ing)?|severe|crisis|collapse(?:s|d)?|hurricane|nationwide|thousands|"
    r"emergency|sharp(?:ly)?|double digits?|historic|massive|shutdown|plunge(?:s|d)?|tumble(?:s|d)?)\b", re.I)


# Event words per topic. Combined with the classifier; the weight is chosen on validation data.
TOPIC_TERMS: dict[str, str] = {
    "inflation": r"inflation|deflation|cost of living|consumer price index|cpi|price (?:rises?|hikes?|increases?|growth)|(?:rising|higher|soaring) (?:prices?|costs?)|prices? (?:rise|rises|rose|surge|jump|climb|fall|drop|soar)\w*",
    "economy": r"econom(?:y|ic|ists?)|recession|gdp|gross domestic product|unemployment|jobless|layoffs?|interest rates?|central bank|tariffs?|tax(?:es)?|wages?|stimulus|consumer confidence|stock markets?|currency|mortgages?",
    "weather": r"weather|hurricanes?|cyclones?|typhoons?|tornado(?:es)?|storms?|snowstorms?|blizzards?|snow|heatwaves?|floods?|flooding|droughts?|cold snap|rainfall|monsoon|wildfires?|frost|hailstorms?",
    "supply_chain": r"supply chains?|shortages?|suppliers?|factory|factories|bottlenecks?|inventory|backlogs?|raw materials?|semiconductors?|out of stock|empty shelves|export ban",
    "product_launch": r"launch(?:es|ed)?|unveils?|unveiled|debuts?|releases?|rolls? out|introduces?|new (?:model|device|smartphone|phone|console|range|product)|pre-?orders?|flagship",
    "festival": r"christmas|diwali|thanksgiving|black friday|cyber monday|easter|halloween|valentine|ramadan|eid|lunar new year|holiday (?:season|shopp\w+|sales)|back to school|festivals?|festive",
    "transport": r"ports?|shipping|freight|cargo|containers?|truck drivers?|haulage|rail(?:way)?|canal|airlines?|flights?|lorries|parcels?|deliver(?:y|ies)|highway",
    "consumer_trend": r"trends?|trending|viral|craze|popularity|gen z|shoppers (?:favor|prefer|choose|turn|trade)|consumers (?:favor|prefer|choose|turn|trade|embrace)|second hand|sustainable|lifestyle",
    "general_retail": r"retailers?|retail sales|store (?:closures?|openings?)|chief executive|quarterly (?:earnings|results)|merger|bankruptcy|shoplifting|loyalty program|stores? to close",
}
_TOPIC = {k: re.compile(rf"\b(?:{v})\b", re.I) for k, v in TOPIC_TERMS.items()}
TOPIC_HIT_CAP = 3


def topic_hits(text: str) -> dict[str, list[str]]:
    out = {}
    for code, pattern in _TOPIC.items():
        hits = sorted({m.group(0).lower() for m in pattern.finditer(text)})
        if hits:
            out[code] = hits
    return out


def combine_topics(classes, probs, hits: dict[str, list[str]], weight: float):
    """Multiply each topic probability by exp(weight x distinct event words), then rescale."""
    import numpy as np
    bonus = np.array([min(len(hits.get(c, [])), TOPIC_HIT_CAP) for c in classes], dtype=float)
    p = np.asarray(probs) * np.exp(weight * bonus)
    return p / p.sum()


def matched_categories(text: str) -> dict[str, list[str]]:
    out = {}
    for code, pattern in _CATEGORY.items():
        hits = sorted({m.lower() for m in pattern.findall(text)})
        if hits:
            out[code] = hits
    return out
