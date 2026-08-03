from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterable, Mapping
from copy import deepcopy
from pathlib import Path
from statistics import NormalDist
from typing import Any

from .models import Agent


AGE_LABELS = {
    "18_24": "resident in the 18–24 age band",
    "25_34": "resident in the 25–34 age band",
    "35_44": "resident in the 35–44 age band",
    "45_54": "resident in the 45–54 age band",
    "55_64": "resident in the 55–64 age band",
    "65_plus": "resident age 65 or older",
}

FICTIONAL_FIRST_NAMES = (
    "Amina", "Ana", "Arun", "Bea", "Cam", "Carla", "Dae", "Devon", "Eli",
    "Fatima", "Gabe", "Hana", "Harper", "Hector", "Imani", "Inez", "Jamie",
    "Jia", "Jo", "Jonah", "Kai", "Keisha", "Leila", "Luis", "Mae", "Malik",
    "Mara", "Mei", "Mina", "Nadia", "Nico", "Noor", "Omar", "Priya", "Quinn",
    "Ravi", "Ren", "Rosa", "Sam", "Sana", "Sofia", "Tariq", "Theo", "Toni",
    "Val", "Wes", "Ximena", "Yara", "Zoe",
)

PET_NAMES = (
    "Bean", "Birdie", "Biscuit", "Blue", "Cedar", "Charlie", "Clover", "Dot",
    "Fern", "Frankie", "Ginger", "Hazel", "Juniper", "Lou", "Maple", "Milo",
    "Mochi", "Nori", "Olive", "Otis", "Pepper", "Pip", "Rosie", "Scout",
    "Sunny", "Teddy", "Waffles", "Winnie",
)


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


def _unique_names(rng: random.Random, count: int) -> list[str]:
    if count <= len(FICTIONAL_FIRST_NAMES):
        return rng.sample(FICTIONAL_FIRST_NAMES, k=count)
    return [rng.choice(FICTIONAL_FIRST_NAMES) for _ in range(count)]


def _rng_for(agent: Agent, seed: int) -> random.Random:
    signature = "|".join(f"{key}={value}" for key, value in sorted(agent.traits.items()))
    digest = hashlib.sha256(f"{seed}|{agent.id}|{signature}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _choice(rng: random.Random, values: list[tuple[Any, float]]) -> Any:
    options = [value for value, _weight in values]
    weights = [weight for _value, weight in values]
    return rng.choices(options, weights=weights, k=1)[0]


def _configured_options(
    priors: Mapping[str, Any],
    key: str,
    fallback: list[tuple[Any, float]],
    *,
    segments: tuple[str, ...] = (),
) -> list[tuple[Any, float]]:
    conditional = priors.get("conditional_distributions", {})
    if isinstance(conditional, Mapping):
        by_key = conditional.get(key, {})
        if isinstance(by_key, Mapping):
            for segment in segments:
                rows = by_key.get(segment)
                parsed = _parse_prior_rows(rows)
                if parsed:
                    return parsed
    distributions = priors.get("distributions", {})
    if isinstance(distributions, Mapping):
        parsed = _parse_prior_rows(distributions.get(key))
        if parsed:
            return parsed
    return fallback


def _parse_prior_rows(value: Any) -> list[tuple[Any, float]]:
    if not isinstance(value, list):
        return []
    result: list[tuple[Any, float]] = []
    for row in value:
        if isinstance(row, Mapping) and "value" in row:
            result.append((row["value"], max(0.0, float(row.get("weight", 1.0)))))
        elif isinstance(row, list) and len(row) == 2:
            result.append((row[0], max(0.0, float(row[1]))))
    return result if sum(weight for _value, weight in result) > 0 else []


def _configured_choice(
    rng: random.Random,
    priors: Mapping[str, Any],
    key: str,
    fallback: list[tuple[Any, float]],
    *,
    segments: tuple[str, ...] = (),
) -> Any:
    return _choice(
        rng,
        _configured_options(priors, key, fallback, segments=segments),
    )


def _configured_range(
    rng: random.Random,
    priors: Mapping[str, Any],
    key: str,
    fallback: tuple[float, float],
) -> float:
    ranges = priors.get("behavior_ranges", {})
    raw = ranges.get(key) if isinstance(ranges, Mapping) else None
    if isinstance(raw, list) and len(raw) == 2:
        low, high = float(raw[0]), float(raw[1])
    else:
        low, high = fallback
    if high < low:
        low, high = high, low
    return rng.uniform(low, high)


def _wilson(p: float, n: int, confidence: float = 0.95) -> list[float]:
    z = NormalDist().inv_cdf((1 + confidence) / 2)
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def persona_for_agent(
    agent: Agent,
    seed: int = 20260731,
    locale: Mapping[str, Any] | None = None,
    priors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    rng = _rng_for(agent, seed)
    locale = dict(locale or {})
    priors = dict(priors or {})
    locale_name = str(locale.get("name") or "the configured locale")
    locale_region = str(locale.get("region") or "the surrounding region")
    nearby_area = str(locale.get("nearby_area") or "the surrounding area")
    age = agent.traits.get("age_band", "unknown")
    student = agent.traits.get("student", "not_enrolled")

    partner_probability = {
        "18_24": 0.18,
        "25_34": 0.54,
        "35_44": 0.7,
        "45_54": 0.72,
        "55_64": 0.7,
        "65_plus": 0.59,
    }.get(age, 0.45)
    partnered = rng.random() < partner_probability
    children_weights = {
        "18_24": [(0, 0.92), (1, 0.07), (2, 0.01)],
        "25_34": [(0, 0.55), (1, 0.28), (2, 0.14), (3, 0.03)],
        "35_44": [(0, 0.24), (1, 0.29), (2, 0.35), (3, 0.1), (4, 0.02)],
        "45_54": [(0, 0.38), (1, 0.26), (2, 0.27), (3, 0.08), (4, 0.01)],
        "55_64": [(0, 0.78), (1, 0.15), (2, 0.06), (3, 0.01)],
        "65_plus": [(0, 0.94), (1, 0.05), (2, 0.01)],
    }.get(age, [(0, 0.8), (1, 0.2)])
    children_at_home = int(_choice(rng, children_weights))
    adult_children_elsewhere = (
        int(_choice(rng, [(0, 0.24), (1, 0.25), (2, 0.34), (3, 0.13), (4, 0.04)]))
        if age in {"55_64", "65_plus"}
        else 0
    )
    roommates = (
        int(_choice(rng, [(0, 0.16), (1, 0.4), (2, 0.3), (3, 0.14)]))
        if student == "college"
        else (1 if age == "18_24" and rng.random() < 0.42 else 0)
    )
    household_size = 1 + int(partnered) + children_at_home + roommates

    owner_probability = {
        "18_24": 0.05,
        "25_34": 0.24,
        "35_44": 0.48,
        "45_54": 0.62,
        "55_64": 0.7,
        "65_plus": 0.72,
    }.get(age, 0.45)
    tenure = "owner" if rng.random() < owner_probability else "renter"
    if tenure == "owner":
        housing_type = _choice(
            rng,
            [
                ("postwar ranch", 0.23),
                ("small historic bungalow", 0.2),
                ("two-story detached home", 0.2),
                ("townhouse or condo", 0.2),
                ("duplex unit", 0.1),
                ("accessible senior condo", 0.07 if age == "65_plus" else 0.01),
            ],
        )
    else:
        housing_type = _choice(
            rng,
            [
                ("older walk-up apartment", 0.25),
                ("modern mixed-use apartment", 0.2),
                ("duplex or triplex unit", 0.2),
                ("rented single-family home", 0.13),
                ("cooperative housing", 0.08),
                ("accessible senior apartment", 0.14 if age == "65_plus" else 0.02),
            ],
        )
    configured_neighborhoods = locale.get("neighborhoods", [])
    neighborhood_options: list[tuple[str, float]] = []
    if isinstance(configured_neighborhoods, list):
        for entry in configured_neighborhoods:
            if isinstance(entry, Mapping) and entry.get("name"):
                neighborhood_options.append(
                    (str(entry["name"]), max(0.0, float(entry.get("weight", 1.0))))
                )
            elif isinstance(entry, str) and entry.strip():
                neighborhood_options.append((entry.strip(), 1.0))
    if not neighborhood_options or not sum(weight for _, weight in neighborhood_options):
        neighborhood_options = [
            ("central neighborhood", 1.0),
            ("north neighborhood", 1.0),
            ("east neighborhood", 1.0),
            ("south neighborhood", 1.0),
            ("west neighborhood", 1.0),
            ("downtown edge", 1.0),
        ]
    neighborhood = _choice(rng, neighborhood_options)
    city_aesthetic = _choice(
        rng,
        [
            ("tree-lined, historic, and walkable", 0.21),
            ("quiet, accessible, and well maintained", 0.2),
            ("dense, mixed-use, and transit connected", 0.15),
            ("eclectic, artsy, and locally owned", 0.15),
            ("green, climate-resilient, and bike friendly", 0.16),
            ("family oriented with parks and schools nearby", 0.13),
        ],
    )

    occupation = _choice(
        rng,
        (
            [("retired professional", 0.34), ("retired public or service worker", 0.27), ("part-time worker", 0.12), ("unpaid caregiver or volunteer", 0.12), ("still-employed professional", 0.15)]
            if age == "65_plus"
            else [("healthcare or education worker", 0.2), ("public-sector worker", 0.12), ("professional or technical worker", 0.25), ("service or retail worker", 0.16), ("skilled trades worker", 0.1), ("small-business worker", 0.1), ("unpaid caregiver", 0.07)]
        ),
    )
    if student == "college":
        occupation = _choice(
            rng,
            [("summer student", 0.48), ("student with part-time job", 0.38), ("graduate researcher", 0.14)],
        )
    education = _choice(
        rng,
        [
            ("graduate or professional degree", 0.42 if age not in {"18_24"} else 0.08),
            ("bachelor’s degree", 0.38 if age not in {"18_24"} else 0.32),
            ("some college or associate degree", 0.13 if age not in {"18_24"} else 0.44),
            ("high-school credential", 0.07 if age not in {"18_24"} else 0.16),
        ],
    )
    income_band = _choice(
        rng,
        [
            ("under $35k", 0.22 if tenure == "renter" else 0.08),
            ("$35k–$65k", 0.28),
            ("$65k–$100k", 0.25),
            ("$100k–$175k", 0.19 if tenure == "owner" else 0.12),
            ("$175k+", 0.08 if tenure == "owner" else 0.03),
        ],
    )
    cost_pressure = _choice(
        rng,
        [
            ("severe", 0.28 if tenure == "renter" else 0.08),
            ("noticeable", 0.42),
            ("manageable", 0.24 if tenure == "renter" else 0.42),
            ("low", 0.06 if tenure == "renter" else 0.08),
        ],
    )

    dogs = int(_choice(rng, [(0, 0.55), (1, 0.36), (2, 0.08), (3, 0.01)]))
    cats = int(_choice(rng, [(0, 0.63), (1, 0.28), (2, 0.08), (3, 0.01)]))
    if tenure == "renter" and housing_type in {"older walk-up apartment", "modern mixed-use apartment"}:
        if rng.random() < 0.35:
            dogs = 0
    other_pets = _choice(rng, [("none", 0.88), ("fish", 0.05), ("bird", 0.03), ("small mammal", 0.04)])
    close_local_friends = int(_choice(rng, [(1, 0.08), (2, 0.15), (3, 0.23), (4, 0.22), (5, 0.17), (6, 0.1), (8, 0.05)]))
    family_proximity = _choice(
        rng,
        [
            (f"in {locale_name}", 0.27),
            (f"elsewhere in {locale_region}", 0.33),
            ("several hours away", 0.23),
            ("mostly out of region or abroad", 0.17),
        ],
    )
    caregiving = _choice(
        rng,
        [("none currently", 0.55), ("helps an older relative", 0.17), ("supports children or grandchildren", 0.2), ("receives occasional family help", 0.08)],
    )
    social_circle = _choice(
        rng,
        [("neighbors and longtime friends", 0.24), ("coworkers and professional peers", 0.2), ("family and school connections", 0.18), ("faith, volunteer, or civic community", 0.16), ("hobby and recreation friends", 0.14), ("mostly online plus a few close locals", 0.08)],
    )

    shopping_pattern = _choice(
        rng,
        [
            ("neighborhood grocery plus occasional farmers market", 0.22),
            ("food co-op and independent downtown shops", 0.14),
            ("large grocery and big-box corridor for price", 0.25),
            ("delivery and online shopping for convenience", 0.14),
            ("discount stores, thrift shops, and careful comparison", 0.15),
            ("small specialty shops and local services", 0.1),
        ],
    )
    transport = _choice(
        rng,
        [
            ("mostly drives", 0.42),
            ("drives but walks for nearby errands", 0.22),
            ("bus and walking", 0.14),
            ("bicycle and walking", 0.1),
            ("mixed car, bus, and rides from others", 0.12),
        ],
    )
    media_habit = _choice(
        rng,
        (
            [("Facebook daily; local news links", 0.47), ("Facebook a few times weekly", 0.28), ("email newsletters and local news", 0.18), ("rare social media", 0.07)]
            if age in {"55_64", "65_plus"}
            else [("Facebook and Instagram", 0.28), ("Instagram and group chats", 0.26), ("Facebook groups and local news", 0.25), ("Reddit, newsletters, and local news", 0.14), ("rare social media", 0.07)]
        ),
    )
    posting_style = _choice(
        rng,
        [("mostly reads and reacts", 0.35), ("shares practical local information", 0.23), ("posts photos and daily-life updates", 0.18), ("asks questions in neighborhood groups", 0.14), ("frequently comments on civic issues", 0.1)],
    )
    trusted_sources = rng.sample(
        [
            "friends with direct experience",
            "local public-radio and newspaper reporting",
            "city documents and meeting video",
            "neighborhood Facebook groups",
            "labor, professional, or community organizations",
            "candidate forums and direct campaign material",
        ],
        k=2,
    )
    civic_tie = _choice(
        rng,
        [("votes but rarely attends meetings", 0.4), ("neighborhood or condo association", 0.18), ("school or parent network", 0.13), ("volunteer or mutual-aid group", 0.11), ("faith community", 0.09), ("frequent civic-meeting participant", 0.09)],
    )
    morning = _choice(rng, [("coffee and local headlines", 0.3), ("dog walk or short neighborhood walk", 0.23), ("commute or school drop-off", 0.2), ("quiet household tasks", 0.15), ("medical, fitness, or caregiving routine", 0.12)])
    if dogs == 0 and morning == "dog walk or short neighborhood walk":
        morning = "short neighborhood walk"
    afternoon = _choice(rng, [("work or appointments", 0.39), ("errands and groceries", 0.2), ("caregiving or family time", 0.16), ("home projects or gardening", 0.14), ("library, park, or volunteer activity", 0.11)])
    evening = _choice(rng, [("family dinner and television", 0.28), ("walk, hobby, or exercise", 0.2), ("streaming and social feeds", 0.2), ("friends, community event, or class", 0.14), ("reading and early night", 0.18)])

    alias = f"Resident-{hashlib.sha1(agent.id.encode()).hexdigest()[:6].upper()}"
    age_label = AGE_LABELS.get(age, "adult of unspecified age")

    member_names = _unique_names(
        rng, int(partnered) + children_at_home + roommates + adult_children_elsewhere
    )
    name_cursor = 0
    household_roster: list[dict[str, str]] = []
    if partnered:
        household_roster.append(
            {
                "fictional_name": member_names[name_cursor],
                "relationship": "spouse or long-term partner",
                "life_stage": AGE_LABELS.get(age, "adult"),
                "daytime_role": _choice(
                    rng,
                    [
                        ("works outside the home", 0.36),
                        ("works partly from home", 0.24),
                        ("retired", 0.2 if age in {"55_64", "65_plus"} else 0.03),
                        ("manages caregiving and household work", 0.12),
                        ("works variable shifts", 0.15),
                    ],
                ),
            }
        )
        name_cursor += 1
    child_stages = {
        "18_24": [("infant or toddler", 0.7), ("preschool age", 0.3)],
        "25_34": [("infant or toddler", 0.45), ("preschool age", 0.35), ("elementary age", 0.2)],
        "35_44": [("preschool age", 0.18), ("elementary age", 0.45), ("middle-school age", 0.25), ("high-school age", 0.12)],
        "45_54": [("elementary age", 0.1), ("middle-school age", 0.25), ("high-school age", 0.45), ("young adult at home", 0.2)],
        "55_64": [("high-school age", 0.25), ("young adult at home", 0.75)],
        "65_plus": [("school-age grandchild", 0.45), ("adult family member", 0.55)],
    }.get(age, [("school-age child", 1.0)])
    for child_number in range(children_at_home):
        household_roster.append(
            {
                "fictional_name": member_names[name_cursor],
                "relationship": (
                    "child or dependent"
                    if age not in {"65_plus"}
                    else "child, grandchild, or dependent"
                ),
                "life_stage": str(_choice(rng, child_stages)),
                "daytime_role": _choice(
                    rng,
                    [
                        ("school, camp, or child care", 0.68),
                        ("home with family during summer", 0.2),
                        ("part-time work or classes", 0.12),
                    ],
                ),
            }
        )
        name_cursor += 1
    for roommate_number in range(roommates):
        household_roster.append(
            {
                "fictional_name": member_names[name_cursor],
                "relationship": "roommate or housemate",
                "life_stage": "young or midlife adult",
                "daytime_role": _choice(
                    rng,
                    [
                        ("summer classes", 0.25),
                        ("full-time job", 0.35),
                        ("part-time or shift work", 0.25),
                        ("research or internship", 0.15),
                    ],
                ),
            }
        )
        name_cursor += 1
    nonresident_family: list[dict[str, str]] = []
    for adult_child_number in range(adult_children_elsewhere):
        nonresident_family.append(
            {
                "fictional_name": member_names[name_cursor],
                "relationship": "adult child living elsewhere",
                "location": _choice(
                    rng,
                    [
                        (f"elsewhere in {nearby_area}", 0.25),
                        (f"elsewhere in {locale_region}", 0.35),
                        ("another state", 0.3),
                        ("outside the United States", 0.1),
                    ],
                ),
                "contact_pattern": _choice(
                    rng,
                    [("calls most days", 0.2), ("weekly call or visit", 0.48), ("checks in a few times monthly", 0.32)],
                ),
            }
        )
        name_cursor += 1

    pet_names = rng.sample(PET_NAMES, k=min(len(PET_NAMES), dogs + cats + int(other_pets != "none")))
    pet_cursor = 0
    pet_roster: list[dict[str, str]] = []
    for _ in range(dogs):
        pet_roster.append(
            {
                "fictional_name": pet_names[pet_cursor],
                "species": "dog",
                "description": _choice(
                    rng,
                    [
                        ("small mixed-breed companion", 0.28),
                        ("medium energetic mixed breed", 0.34),
                        ("older calm rescue", 0.22),
                        ("large family dog", 0.16),
                    ],
                ),
                "routine": _choice(
                    rng,
                    [("two neighborhood walks", 0.55), ("short walks and backyard time", 0.3), ("dog-park or trail outing", 0.15)],
                ),
            }
        )
        pet_cursor += 1
    for _ in range(cats):
        pet_roster.append(
            {
                "fictional_name": pet_names[pet_cursor],
                "species": "cat",
                "description": _choice(
                    rng,
                    [("indoor rescue", 0.55), ("older lap cat", 0.25), ("young active cat", 0.2)],
                ),
                "routine": _choice(
                    rng,
                    [("watches the street from a window", 0.4), ("follows the evening routine", 0.35), ("wakes the household for breakfast", 0.25)],
                ),
            }
        )
        pet_cursor += 1
    if other_pets != "none":
        pet_roster.append(
            {
                "fictional_name": pet_names[pet_cursor],
                "species": str(other_pets),
                "description": "small household pet",
                "routine": "fed or checked morning and evening",
            }
        )

    bedrooms = max(
        1,
        min(
            5,
            math.ceil(household_size / 2)
            + int(_choice(rng, [(-1, 0.08), (0, 0.58), (1, 0.3), (2, 0.04)])),
        ),
    )
    home_era = {
        "small historic bungalow": "built before 1940",
        "older walk-up apartment": "built before 1970",
        "postwar ranch": "built between the 1940s and 1960s",
        "two-story detached home": "built or substantially updated after 1970",
        "modern mixed-use apartment": "built after 2000",
        "accessible senior apartment": "built or renovated for modern accessibility",
        "accessible senior condo": "built or renovated for modern accessibility",
    }.get(housing_type, "built or substantially updated between 1960 and 2000")
    home_features = rng.sample(
        [
            "mature shade trees nearby",
            "a small porch, balcony, or stoop",
            "limited storage",
            "a work-from-home corner",
            "older plumbing or finishes",
            "a recently updated kitchen",
            "space for books, art, or hobby supplies",
            "easy access to a bus stop or walking route",
            "one flexible guest or caregiving space",
        ],
        k=3,
    )
    outdoor_space = _choice(
        rng,
        [
            ("private yard", 0.43 if "home" in housing_type or "ranch" in housing_type or "bungalow" in housing_type else 0.08),
            ("shared courtyard or lawn", 0.3),
            ("small porch or balcony", 0.26),
            ("no private outdoor space", 0.18),
        ],
    )
    vehicle_count = int(
        _choice(
            rng,
            [(0, 0.5), (1, 0.4), (2, 0.1)]
            if transport in {"bus and walking", "bicycle and walking"}
            else [(0, 0.05), (1, 0.58), (2, 0.32), (3, 0.05)],
        )
    )
    years_at_address = _choice(
        rng,
        [
            ("under 2 years", 0.22 if tenure == "renter" else 0.08),
            ("2–5 years", 0.32),
            ("6–15 years", 0.27),
            ("more than 15 years", 0.19 if tenure == "renter" else 0.33),
        ],
    )
    home_tradeoff = _choice(
        rng,
        [
            ("accepts less space to be near daily destinations", 0.23),
            ("accepts a longer trip for more space or lower cost", 0.26),
            ("stays because moving costs feel prohibitive", 0.25),
            ("feels the current location is a strong fit", 0.26),
        ],
    )

    shopping_destinations = {
        "neighborhood grocery plus occasional farmers market": [
            "a nearby full-service grocery",
            "the farmers market or a farm stand twice monthly",
            "a neighborhood pharmacy",
        ],
        "food co-op and independent downtown shops": [
            "a member food co-op",
            "independent downtown shops",
            "the farmers market for produce",
        ],
        "large grocery and big-box corridor for price": [
            "a large supermarket on the commercial corridor",
            "a warehouse or big-box store for household staples",
            "a discount pharmacy",
        ],
        "delivery and online shopping for convenience": [
            "a grocery-delivery service",
            "online household orders",
            "a nearby convenience stop for forgotten items",
        ],
        "discount stores, thrift shops, and careful comparison": [
            "a discount grocer",
            "area thrift and resale shops",
            "whichever pharmacy has the lower current price",
        ],
        "small specialty shops and local services": [
            "a specialty neighborhood market",
            "independent service businesses",
            "a larger grocery trip every week or two",
        ],
    }[shopping_pattern]

    available_connection_names = [
        name for name in FICTIONAL_FIRST_NAMES if name not in set(member_names)
    ]
    connection_names = rng.sample(
        available_connection_names, k=min(4, close_local_friends + 1)
    )
    connection_roles = [
        ("neighbor", "talks on the sidewalk and trades practical favors"),
        ("longtime friend", "meets for coffee, a walk, or dinner every week or two"),
        ("coworker or former coworker", "exchanges work news and local recommendations"),
        ("relative or chosen-family member", "checks in by text and helps during busy weeks"),
    ]
    relationship_roster = [
        {
            "fictional_name": connection_names[index],
            "relationship": role,
            "shared_context": context,
            "political_talk": _choice(
                rng,
                [("rare and indirect", 0.35), ("occasional issue discussion", 0.47), ("frequent but not always aligned", 0.18)],
            ),
        }
        for index, (role, context) in enumerate(connection_roles[: len(connection_names)])
    ]

    weekend = _choice(
        rng,
        [
            ("yard, balcony, or home projects followed by errands", 0.24),
            ("a park or trail visit and a casual meal", 0.21),
            ("family visits, caregiving, or children’s activities", 0.22),
            ("library, market, arts, or volunteer time", 0.18),
            ("quiet recovery time at home", 0.15),
        ],
    )
    recurring_places = rng.sample(
        [
            "a neighborhood park or walking loop",
            "the public library",
            "a coffee shop or casual restaurant",
            "a recreation, fitness, or senior center",
            "a faith or community space",
            "a friend or relative’s home",
            "a school, camp, or child-care stop",
            "a volunteer or mutual-aid activity",
        ],
        k=3,
    )
    city_must_haves = rng.sample(
        [
            "continuous sidewalks and safe crossings",
            "mature trees and usable shade",
            "reliable basic services",
            "places to sit and meet without spending much",
            "nearby groceries and daily errands",
            "housing for multiple incomes and life stages",
            "frequent transit and predictable travel times",
            "parks, trails, and protected natural areas",
            "independent storefronts and local art",
        ],
        k=3,
    )
    city_friction = _choice(
        rng,
        [
            ("housing or property costs", 0.3),
            ("road conditions and construction disruption", 0.18),
            ("traffic, parking, or unsafe crossings", 0.2),
            ("utility costs and reliability", 0.12),
            ("feeling unheard by public institutions", 0.12),
            ("getting around with limited mobility or without a car", 0.08),
        ],
    )

    first_dog = next((pet for pet in pet_roster if pet["species"] == "dog"), None)
    first_cat = next((pet for pet in pet_roster if pet["species"] == "cat"), None)
    if first_dog:
        pet_post = f"{first_dog['fictional_name']} turned the morning walk into a full inspection of every shady tree on the block."
    elif first_cat:
        pet_post = f"{first_cat['fictional_name']} claimed the best window before breakfast and supervised the whole block from there."
    else:
        pet_post = f"The {morning.lower()} routine ran a little late, but the first quiet hour at home was welcome."
    normal_posts = [
        pet_post,
        f"Has anyone nearby found a calmer time for {shopping_destinations[0]}? The usual trip took longer than expected today.",
        f"Small thing from the trip home: {city_must_haves[0]} can really shape how comfortable a block feels.",
        f"This weekend is mostly {weekend.lower()}, with a stop at {recurring_places[0]} if the weather cooperates.",
        f"A practical neighborhood question about travel conditions and whether tomorrow’s errands need extra time; this household {transport.lower()}.",
    ]

    age_ranges = priors.get("age_ranges", {})
    default_age_ranges = {
        "18_24": [18, 24],
        "25_34": [25, 34],
        "35_44": [35, 44],
        "45_54": [45, 54],
        "55_64": [55, 64],
        "65_plus": [65, 91],
    }
    bounds = (
        age_ranges.get(age, default_age_ranges.get(age, [25, 74]))
        if isinstance(age_ranges, Mapping)
        else default_age_ranges.get(age, [25, 74])
    )
    exact_age = rng.randint(int(bounds[0]), int(bounds[1]))
    life_stage = (
        "older adult balancing independence, health, family, and community ties"
        if age == "65_plus"
        else "late-career or early-retirement adult"
        if age == "55_64"
        else "midlife adult with established household and work routines"
        if age in {"35_44", "45_54"}
        else "early-career adult building household and local ties"
        if age == "25_34"
        else "young adult in a transitional education or work stage"
    )
    if student == "college":
        life_stage = "college student balancing summer coursework, work, and housing"

    work_sector = _configured_choice(
        rng,
        priors,
        "work_sector",
        [
            ("education and research", 0.2),
            ("health and care services", 0.18),
            ("government or public service", 0.12),
            ("professional and technical services", 0.2),
            ("retail, food, and hospitality", 0.14),
            ("construction, maintenance, or skilled trades", 0.08),
            ("retired or unpaid household work", 0.08),
        ],
        segments=(age, student),
    )
    work_schedule = _configured_choice(
        rng,
        priors,
        "work_schedule",
        [
            ("predictable weekday daytime schedule", 0.47),
            ("hybrid or flexible knowledge-work schedule", 0.2),
            ("variable shifts including evenings or weekends", 0.17),
            ("part-time or seasonal schedule", 0.09),
            ("retired, caregiving, or volunteer-led schedule", 0.07),
        ],
        segments=(age, student),
    )
    if "retired" in occupation or age == "65_plus" and "employed" not in occupation:
        work_schedule = "retired, caregiving, or volunteer-led schedule"
    remote_days = int(
        _configured_choice(
            rng,
            priors,
            "remote_days_per_week",
            [(0, 0.52), (1, 0.13), (2, 0.16), (3, 0.11), (4, 0.04), (5, 0.04)],
            segments=(work_sector,),
        )
    )
    commute_minutes = int(
        _configured_choice(
            rng,
            priors,
            "one_way_commute_minutes",
            [(0, 0.12), (10, 0.18), (20, 0.3), (30, 0.22), (45, 0.12), (60, 0.06)],
            segments=(transport,),
        )
    )
    job_stability = _configured_choice(
        rng,
        priors,
        "job_stability",
        [("stable", 0.55), ("mostly stable", 0.25), ("uncertain", 0.13), ("precarious", 0.07)],
        segments=(work_sector,),
    )
    time_scarcity = _configured_choice(
        rng,
        priors,
        "time_scarcity",
        [("low", 0.16), ("moderate", 0.42), ("high", 0.32), ("severe", 0.1)],
        segments=(work_schedule, caregiving),
    )
    if "unpaid caregiver" in occupation:
        work_sector = "unpaid household and caregiving work"
        work_schedule = "caregiving-led variable household schedule"
        remote_days = 0
        commute_minutes = 0
        job_stability = "not applicable to unpaid work"
    elif "retired" in occupation:
        work_sector = "retired from paid employment"
        work_schedule = "retired, caregiving, or volunteer-led schedule"
        remote_days = 0
        commute_minutes = 0
        job_stability = "retired"
    elif student == "college":
        work_sector = "education, research, or student employment"
        work_schedule = "summer coursework with variable work or research hours"
        commute_minutes = min(commute_minutes, 30)

    monthly_housing_cost = _configured_choice(
        rng,
        priors,
        "monthly_housing_cost_band",
        (
            [("under $1,200", 0.2), ("$1,200–$1,800", 0.31), ("$1,800–$2,600", 0.3), ("$2,600+", 0.19)]
            if tenure == "renter"
            else [("under $1,200", 0.29), ("$1,200–$1,800", 0.27), ("$1,800–$2,600", 0.25), ("$2,600+", 0.19)]
        ),
        segments=(tenure, income_band),
    )
    utility_pressure = _configured_choice(
        rng,
        priors,
        "utility_cost_pressure",
        [("low", 0.15), ("noticeable", 0.48), ("high", 0.29), ("severe", 0.08)],
        segments=(cost_pressure,),
    )
    maintenance_backlog = _configured_choice(
        rng,
        priors,
        "maintenance_backlog",
        [("none", 0.2), ("minor projects", 0.44), ("one costly concern", 0.27), ("multiple deferred needs", 0.09)],
        segments=(tenure, home_era),
    )

    mobility_needs = _configured_choice(
        rng,
        priors,
        "mobility_access",
        [("no regular mobility constraint", 0.72), ("benefits from seating and shorter walks", 0.14), ("needs reliable step-free access", 0.08), ("often coordinates rides or assistance", 0.06)],
        segments=(age,),
    )
    broadband_reliability = _configured_choice(
        rng,
        priors,
        "broadband_reliability",
        [("reliable home broadband", 0.84), ("usually reliable but expensive", 0.1), ("intermittent or mobile-first", 0.06)],
        segments=(income_band,),
    )
    devices = rng.sample(
        ["smartphone", "laptop or desktop", "tablet", "smart television"],
        k=int(_choice(rng, [(1, 0.1), (2, 0.45), (3, 0.35), (4, 0.1)])),
    )
    active_windows = rng.sample(
        ["early morning", "midday break", "late afternoon", "after dinner", "late evening"],
        k=2,
    )
    platform_cadence = _configured_choice(
        rng,
        priors,
        "platform_cadence",
        [("brief checks several times daily", 0.33), ("one or two longer sessions daily", 0.3), ("a few sessions weekly", 0.25), ("rarely checks social feeds", 0.12)],
        segments=(age,),
    )

    format_means = priors.get("format_affinity_means", {})
    format_means = format_means if isinstance(format_means, Mapping) else {}

    def affinity(name: str, fallback: float) -> float:
        mean = float(format_means.get(name, fallback))
        return max(0.03, min(0.97, rng.gauss(mean, 0.16)))

    content_affinities = {
        "policy_promotion": affinity("policy_promotion", 0.56),
        "community_fluff": affinity("community_fluff", 0.52),
        "endorsement": affinity("endorsement", 0.45),
        "testimonial": affinity("testimonial", 0.49),
        "meme": affinity("meme", 0.38 if age in {"55_64", "65_plus"} else 0.58),
        "policy_contrast": affinity("policy_contrast", 0.5),
        "record_critique": affinity("record_critique", 0.43),
        "attack": affinity("attack", 0.31),
        "attack_poster": affinity("attack_poster", 0.28),
        "rebuttal": affinity("rebuttal", 0.42),
        "event_notice": affinity("event_notice", 0.47),
        "event_recap": affinity("event_recap", 0.51),
    }
    verification_tendency = _configured_range(
        rng, priors, "verification_tendency", (0.18, 0.88)
    )
    attack_skepticism = _configured_range(
        rng, priors, "attack_skepticism", (0.22, 0.92)
    )
    share_threshold = _configured_range(
        rng, priors, "share_threshold", (0.25, 0.86)
    )
    social_influence = _configured_range(
        rng, priors, "social_influence", (0.18, 0.82)
    )
    disagreement_tolerance = _configured_range(
        rng, priors, "disagreement_tolerance", (0.2, 0.9)
    )
    event_multiplier = _configured_range(
        rng, priors, "event_attendance_multiplier", (0.55, 1.6)
    )
    voting_regularity = _configured_choice(
        rng,
        priors,
        "voting_regularity",
        [("nearly every local election", 0.44), ("most major and some local elections", 0.32), ("inconsistent local voter", 0.18), ("rare voter", 0.06)],
        segments=(age, civic_tie),
    )
    candidate_familiarity = _configured_choice(
        rng,
        priors,
        "candidate_familiarity",
        [("high", 0.22), ("moderate", 0.39), ("low", 0.3), ("almost none", 0.09)],
        segments=(civic_tie, years_at_address),
    )
    conflict_style = _configured_choice(
        rng,
        priors,
        "conflict_style",
        [("avoids public arguments", 0.38), ("asks clarifying questions", 0.29), ("states a view and disengages", 0.2), ("enjoys sustained debate", 0.13)],
        segments=(posting_style,),
    )
    local_places = priors.get("local_places", [])
    grounded_places = [
        str(row.get("label") or row.get("name"))
        for row in local_places
        if isinstance(row, Mapping) and (row.get("label") or row.get("name"))
    ]
    if grounded_places:
        recurring_places = rng.sample(
            grounded_places, k=min(3, len(grounded_places))
        )
    five_day_schedule = [
        {
            "day": day,
            "available_windows": rng.sample(
                ["morning", "midday", "late afternoon", "evening"],
                k=1 if time_scarcity in {"high", "severe"} else 2,
            ),
            "main_obligation": _choice(
                rng,
                [
                    (work_schedule, 0.45),
                    (caregiving, 0.2),
                    ("household errands and appointments", 0.2),
                    (weekend, 0.15),
                ],
            ),
        }
        for day in range(1, 6)
    ]

    life_story = (
        f"{alias} is a fictional {age_label} whose main role is {occupation}, living in a {bedrooms}-bedroom "
        f"{housing_type} in the {neighborhood}. The household has {_plural(household_size, 'person', 'people')}, "
        f"including {_plural(children_at_home, 'child', 'children')} at home, and cares for "
        f"{_plural(dogs, 'dog')} and {_plural(cats, 'cat')}. They have lived there {years_at_address}; "
        f"the central housing tradeoff is that the household {home_tradeoff}. They want {locale_name} to feel "
        f"{city_aesthetic}, shop mainly through {shopping_pattern}, and organize their social life around "
        f"{social_circle}. A normal weekday starts with {morning}, often includes {afternoon}, "
        f"and winds down with {evening}—not politics."
    )
    return {
        "id": f"persona-{agent.id}",
        "linked_agent_id": agent.id,
        "alias": alias,
        "life_story": life_story,
        "demographics": dict(agent.traits),
        "identity_and_life_stage": {
            "synthetic_exact_age": exact_age,
            "life_stage": life_stage,
            "years_at_address": years_at_address,
        },
        "household": {
            "partnered": partnered,
            "children_at_home": children_at_home,
            "adult_children_elsewhere": adult_children_elsewhere,
            "roommates": roommates,
            "household_size": household_size,
            "caregiving_role": caregiving,
            "resident_roster": household_roster,
            "nonresident_family": nonresident_family,
        },
        "pets": {
            "dogs": dogs,
            "cats": cats,
            "other": other_pets,
            "pet_roster": pet_roster,
        },
        "home": {
            "tenure": tenure,
            "housing_type": housing_type,
            "neighborhood_area": neighborhood,
            "cost_pressure": cost_pressure,
            "bedrooms": bedrooms,
            "approximate_era": home_era,
            "years_at_address": years_at_address,
            "outdoor_space": outdoor_space,
            "features_and_constraints": home_features,
            "central_tradeoff": home_tradeoff,
        },
        "work_and_resources": {
            "occupation": occupation,
            "education": education,
            "household_income_band": income_band,
            "sector": work_sector,
            "schedule": work_schedule,
            "remote_days_per_week": remote_days,
            "one_way_commute_minutes": commute_minutes,
            "job_stability": job_stability,
            "time_scarcity": time_scarcity,
        },
        "housing_finances": {
            "monthly_housing_cost_band": monthly_housing_cost,
            "utility_cost_pressure": utility_pressure,
            "maintenance_backlog": maintenance_backlog,
            "renewal_or_tax_concern": (
                "rent renewal and possible increase"
                if tenure == "renter"
                else "property taxes, insurance, and major repairs"
            ),
        },
        "access_and_digital_life": {
            "mobility_access": mobility_needs,
            "broadband": broadband_reliability,
            "devices": devices,
            "active_windows": active_windows,
            "platform_cadence": platform_cadence,
        },
        "preferences": {
            "city_aesthetic": city_aesthetic,
            "shopping_pattern": shopping_pattern,
            "shopping_destinations": shopping_destinations,
            "transport_pattern": transport,
            "household_vehicle_count": vehicle_count,
            "civic_tie": civic_tie,
            "city_must_haves": city_must_haves,
            "largest_city_friction": city_friction,
        },
        "relationships": {
            "close_local_friends": close_local_friends,
            "family_proximity": family_proximity,
            "social_circle": social_circle,
            "fictional_connection_roster": relationship_roster,
            "social_influence": social_influence,
            "disagreement_tolerance": disagreement_tolerance,
            "conflict_style": conflict_style,
        },
        "media_and_trust": {
            "media_habit": media_habit,
            "posting_style": posting_style,
            "trusted_sources": trusted_sources,
        },
        "content_reception": {
            "format_affinities": content_affinities,
            "verification_tendency": verification_tendency,
            "attack_skepticism": attack_skepticism,
            "share_threshold": share_threshold,
        },
        "civic_behavior": {
            "voting_regularity": voting_regularity,
            "candidate_familiarity": candidate_familiarity,
            "event_attendance_multiplier": event_multiplier,
            "information_seeking": _configured_choice(
                rng,
                priors,
                "information_seeking",
                [("actively cross-checks", 0.18), ("checks trusted local sources", 0.42), ("relies on social recommendations", 0.27), ("rarely seeks more detail", 0.13)],
                segments=(posting_style,),
            ),
        },
        "daily_routine": {
            "weekday_morning": morning,
            "weekday_afternoon": afternoon,
            "weekday_evening": evening,
            "weekend_pattern": weekend,
            "recurring_places": recurring_places,
            "five_day_schedule": five_day_schedule,
        },
        "issue_interests": list(dict.fromkeys(agent.interest_text.split())),
        "normal_post_examples": normal_posts,
        "behavioral_parameters": {
            "activity": agent.activity,
            "susceptibility": agent.susceptibility,
            "confidence": agent.confidence,
            "initial_opinion": agent.initial_opinion,
        },
        "provenance": {
            "demographic_traits": "sampled from the adjusted composition model",
            "lifestyle_fields": "deterministic synthetic draws from the configured persona-prior snapshot",
            "persona_priors_schema": priors.get("schema", "built-in-generic-defaults"),
            "prior_sources": list(priors.get("source_refs", [])),
            "not_real_person": True,
        },
    }


def _interest_similarity(left: Agent, right: Agent) -> float:
    dot = sum(a * b for a, b in zip(left.interests, right.interests))
    left_norm = math.sqrt(sum(value * value for value in left.interests))
    right_norm = math.sqrt(sum(value * value for value in right.interests))
    return dot / (left_norm * right_norm) if left_norm and right_norm else 0.0


def _select_persona_seeds(
    population: list[Agent], count: int, seed: int
) -> list[Agent]:
    """Cover rare age/student/race cells, then fill the panel deterministically."""

    rng = random.Random(seed + 7_771)
    cells: defaultdict[tuple[str, str, str], list[Agent]] = defaultdict(list)
    for agent in population:
        cells[
            (
                agent.traits.get("age_band", "unknown"),
                agent.traits.get("student", "unknown"),
                agent.traits.get("race", "unknown"),
            )
        ].append(agent)
    seeds: list[Agent] = []
    for key in sorted(cells):
        if len(seeds) >= count:
            break
        seeds.append(rng.choice(cells[key]))
    selected_ids = {agent.id for agent in seeds}
    remaining = [agent for agent in population if agent.id not in selected_ids]
    seeds.extend(rng.sample(remaining, k=count - len(seeds)))
    return sorted(seeds, key=lambda agent: agent.id)


def _assignment_score(agent: Agent, seed_agent: Agent, persona_id: str) -> tuple[float, int]:
    weights = {
        "age_band": 6.0,
        "student": 5.0,
        "race": 2.5,
        "hispanic": 1.25,
        "home_language": 1.0,
        "nativity": 0.75,
        "sex": 0.35,
    }
    score = sum(
        weight
        for trait, weight in weights.items()
        if agent.traits.get(trait) == seed_agent.traits.get(trait)
    )
    score += 1.5 * _interest_similarity(agent, seed_agent)
    digest = hashlib.sha256(f"{agent.id}|{persona_id}".encode()).digest()
    tie_breaker = int.from_bytes(digest[:8], "big")
    return score, tie_breaker


def _distribution(personas: list[dict[str, Any]], path: tuple[str, ...]) -> list[dict[str, Any]]:
    groups: defaultdict[str, dict[str, float]] = defaultdict(
        lambda: {"agent_count": 0.0, "represented_population": 0.0}
    )
    for persona in personas:
        value: Any = persona
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        groups[str(value)]["agent_count"] += int(persona.get("agent_count", 0))
        groups[str(value)]["represented_population"] += float(
            persona.get("represented_population", 0.0)
        )
    total_agents = sum(int(persona.get("agent_count", 0)) for persona in personas)
    total_population = sum(
        float(persona.get("represented_population", 0.0)) for persona in personas
    )
    return [
        {
            "value": value,
            "count": int(values["agent_count"]),
            "agent_count": int(values["agent_count"]),
            "share": values["agent_count"] / total_agents,
            "represented_population": values["represented_population"],
            "represented_share": values["represented_population"] / total_population,
            "sample_95_interval": _wilson(
                values["agent_count"] / total_agents, total_agents
            ),
        }
        for value, values in sorted(
            groups.items(), key=lambda item: (-item[1]["agent_count"], item[0])
        )
    ]


def _catalog_distributions(personas: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    paths = {
        "age_band": ("demographics", "age_band"),
        "student": ("demographics", "student"),
        "student_level": ("demographics", "student_level"),
        "race": ("demographics", "race"),
        "sex": ("demographics", "sex"),
        "hispanic": ("demographics", "hispanic"),
        "nativity": ("demographics", "nativity"),
        "home_language": ("demographics", "home_language"),
        "housing_tenure": ("home", "tenure"),
        "housing_type": ("home", "housing_type"),
        "bedrooms": ("home", "bedrooms"),
        "household_size": ("household", "household_size"),
        "children_at_home": ("household", "children_at_home"),
        "dogs": ("pets", "dogs"),
        "cats": ("pets", "cats"),
        "city_aesthetic": ("preferences", "city_aesthetic"),
        "shopping_pattern": ("preferences", "shopping_pattern"),
        "media_habit": ("media_and_trust", "media_habit"),
    }
    return {key: _distribution(personas, path) for key, path in paths.items()}


def build_persona_catalog(
    agents: Iterable[Agent],
    *,
    count: int = 72,
    seed: int = 20260731,
    represented_population: float | None = None,
    locale: Mapping[str, Any] | None = None,
    priors: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    population = list(agents)
    if not 50 <= count <= 100:
        raise ValueError("detailed persona count must be between 50 and 100")
    if count > len(population):
        raise ValueError("persona count cannot exceed simulated agent count")
    selected = _select_persona_seeds(population, count, seed)
    personas = [
        persona_for_agent(agent, seed, locale=locale, priors=priors)
        for agent in selected
    ]
    total = represented_population or sum(agent.weight for agent in population)
    profile_agents = {persona["id"]: [] for persona in personas}
    profile_seeds = {
        persona["id"]: selected[index] for index, persona in enumerate(personas)
    }
    seed_profile = {
        persona["linked_agent_id"]: persona["id"] for persona in personas
    }
    agent_assignments: dict[str, str] = {}
    for agent in population:
        profile_id = seed_profile.get(agent.id)
        if profile_id is None:
            profile_id = max(
                profile_seeds,
                key=lambda candidate_id: _assignment_score(
                    agent, profile_seeds[candidate_id], candidate_id
                ),
            )
        agent_assignments[agent.id] = profile_id
        profile_agents[profile_id].append(agent)
    for persona in personas:
        assigned = profile_agents[persona["id"]]
        represented = sum(agent.weight for agent in assigned)
        persona["agent_count"] = len(assigned)
        persona["assigned_agent_ids"] = [agent.id for agent in assigned]
        persona["modeled_share"] = represented / total
        persona["represented_population"] = represented
    distributions = _catalog_distributions(personas)
    return {
        "schema": "swarmlab-deep-synthetic-personas-v4",
        "profile_count": count,
        "simulated_agent_count": len(population),
        "represented_population": total,
        "agent_assignments": agent_assignments,
        "profiles": personas,
        "distributions": distributions,
        "allocation": {
            "method": "nearest seeded archetype by demographic traits and issue-interest similarity",
            "minimum_agents_per_persona": min(
                int(persona["agent_count"]) for persona in personas
            ),
            "maximum_agents_per_persona": max(
                int(persona["agent_count"]) for persona in personas
            ),
            "all_agents_assigned_once": len(agent_assignments) == len(population),
        },
        "uncertainty": {
            "method": "Wilson intervals across the allocated finite synthetic swarm",
            "effective_panel_n": len(population),
            "persona_archetype_count": count,
            "approximate_95_margin_at_50_percent": 1.96
            * math.sqrt(0.25 / len(population)),
            "covers": "finite-swarm allocation variation for displayed category shares",
            "does_not_cover": [
                "Census source sampling error",
                "seasonal-presence model error",
                "lifestyle-prior error",
                "political behavior or turnout error",
            ],
        },
        "warnings": [
            "Every profile is fictional and many lifestyle details are generated assumptions.",
            "Do not use these profiles for real-person identification, political targeting, or ad delivery.",
            "The panel is designed for simulation coverage and narrative testing, not factual neighborhood description.",
        ],
        "persona_priors": {
            "schema": (priors or {}).get("schema", "built-in-generic-defaults"),
            "as_of": (priors or {}).get("as_of"),
            "source_refs": list((priors or {}).get("source_refs", [])),
        },
    }


def load_persona_catalog(
    path: str | Path,
    agents: Iterable[Agent],
) -> dict[str, Any]:
    """Load a portable persona JSON and allocate every current swarm agent to it."""

    population = list(agents)
    with Path(path).open(encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, dict):
        raise ValueError("persona catalog must contain a JSON object")
    profiles = [
        deepcopy(dict(profile))
        for profile in raw.get("profiles", [])
        if isinstance(profile, Mapping) and profile.get("id")
    ]
    if not profiles:
        raise ValueError("persona catalog must contain at least one profile")
    profile_ids = [str(profile["id"]) for profile in profiles]
    if len(set(profile_ids)) != len(profile_ids):
        raise ValueError("persona profile IDs must be unique")
    profile_by_id = dict(zip(profile_ids, profiles))
    supplied = raw.get("agent_assignments", {})
    supplied = dict(supplied) if isinstance(supplied, Mapping) else {}

    def assignment_score(agent: Agent, profile: Mapping[str, Any]) -> tuple[float, int]:
        demographics = profile.get("demographics", {})
        demographics = demographics if isinstance(demographics, Mapping) else {}
        weights = {
            "age_band": 6.0,
            "student": 5.0,
            "race": 2.5,
            "hispanic": 1.25,
            "home_language": 1.0,
            "nativity": 0.75,
            "sex": 0.35,
        }
        score = sum(
            weight
            for trait, weight in weights.items()
            if demographics.get(trait) == agent.traits.get(trait)
        )
        digest = hashlib.sha256(
            f"{agent.id}|{profile.get('id')}".encode()
        ).digest()
        return score, int.from_bytes(digest[:8], "big")

    def assignment_compatible(agent: Agent, profile: Mapping[str, Any]) -> bool:
        demographics = profile.get("demographics", {})
        if not isinstance(demographics, Mapping):
            return False
        return all(
            trait not in demographics
            or str(demographics.get(trait)) == agent.traits.get(trait)
            for trait in ("age_band", "student", "race")
        )

    assignments: dict[str, str] = {}
    allocated: defaultdict[str, list[Agent]] = defaultdict(list)
    for agent in population:
        requested = str(supplied.get(agent.id, ""))
        profile_id = requested if (
            requested in profile_by_id
            and assignment_compatible(agent, profile_by_id[requested])
        ) else max(
            profile_ids,
            key=lambda candidate_id: assignment_score(
                agent, profile_by_id[candidate_id]
            ),
        )
        assignments[agent.id] = profile_id
        allocated[profile_id].append(agent)
    total = sum(agent.weight for agent in population)
    for profile_id, profile in profile_by_id.items():
        members = allocated[profile_id]
        represented = sum(agent.weight for agent in members)
        demographics = profile.get("demographics", {})
        if not isinstance(demographics, dict):
            demographics = {}
            profile["demographics"] = demographics
        for trait in (
            "age_band",
            "student",
            "student_level",
            "race",
            "sex",
            "hispanic",
            "nativity",
            "home_language",
        ):
            values = {agent.traits.get(trait) for agent in members}
            values.discard(None)
            if len(values) == 1:
                demographics[trait] = str(next(iter(values)))
        profile["agent_count"] = len(members)
        profile["assigned_agent_ids"] = [agent.id for agent in members]
        profile["represented_population"] = represented
        profile["modeled_share"] = represented / total if total else 0.0
    result = deepcopy(raw)
    result["profiles"] = profiles
    result["profile_count"] = len(profiles)
    result["simulated_agent_count"] = len(population)
    result["represented_population"] = total
    result["agent_assignments"] = assignments
    result["distributions"] = _catalog_distributions(profiles)
    result["allocation"] = {
        "method": "configured assignments with deterministic demographic fallback",
        "minimum_agents_per_persona": min(
            (int(profile["agent_count"]) for profile in profiles), default=0
        ),
        "maximum_agents_per_persona": max(
            (int(profile["agent_count"]) for profile in profiles), default=0
        ),
        "all_agents_assigned_once": len(assignments) == len(population),
    }
    result["source_file"] = str(Path(path))
    return result


def resolve_persona_catalog(
    agents: Iterable[Agent],
    scenario: Mapping[str, Any],
    scenario_directory: str | Path,
    *,
    locale: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Use a configured persona JSON, or deterministically generate one."""

    population = list(agents)
    configured = scenario.get("persona_catalog")
    if configured:
        path = Path(str(configured))
        if not path.is_absolute():
            path = Path(scenario_directory) / path
        catalog = load_persona_catalog(path, population)
    else:
        catalog = build_persona_catalog(
            population,
            count=int(scenario.get("persona_count", 72)),
            seed=int(scenario.get("seed", 1)),
            represented_population=sum(agent.weight for agent in population),
            locale=locale,
            priors=(
                scenario.get("persona_priors", {})
                if isinstance(scenario.get("persona_priors", {}), Mapping)
                else {}
            ),
        )
    survey = scenario.get("initial_persona_survey", {})
    if isinstance(survey, Mapping) and survey.get("enabled", False):
        for profile in catalog.get("profiles", []):
            if not isinstance(profile, dict):
                continue
            behavioral = profile.setdefault("behavioral_parameters", {})
            if isinstance(behavioral, dict):
                behavioral["initial_opinion"] = 0.0
                behavioral["initialization_source"] = "pending_persona_survey"
    return catalog


def persona_live_state(
    agents: Iterable[Agent],
    catalog: dict[str, Any],
    activities: dict[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    by_id = {agent.id: agent for agent in agents}
    activities = activities or {}
    result: dict[str, dict[str, Any]] = {}
    for persona in catalog.get("profiles", []):
        member_ids = persona.get("assigned_agent_ids") or [
            persona.get("linked_agent_id")
        ]
        members = [by_id[agent_id] for agent_id in member_ids if agent_id in by_id]
        if not members:
            continue
        total = sum(agent.weight for agent in members)
        negative = sum(agent.weight for agent in members if agent.opinion < -0.2)
        positive = sum(agent.weight for agent in members if agent.opinion > 0.2)
        votes: defaultdict[str, float] = defaultdict(float)
        for agent in members:
            if agent.vote_choice:
                votes[agent.vote_choice] += agent.weight
        result[str(persona["id"])] = {
            "agent_count": len(members),
            "represented_population": total,
            "mean_opinion": sum(agent.weight * agent.opinion for agent in members)
            / total,
            "initial_opinion": sum(
                agent.weight * agent.initial_opinion for agent in members
            )
            / total,
            "mean_turnout_probability": sum(
                agent.weight * agent.turnout_probability for agent in members
            )
            / total,
            "initial_turnout_probability": sum(
                agent.weight * agent.initial_turnout_probability for agent in members
            )
            / total,
            "turnout_probability_range": [
                min(agent.turnout_probability for agent in members),
                max(agent.turnout_probability for agent in members),
            ],
            "exposures": sum(agent.exposures for agent in members),
            "political_exposures": sum(
                agent.political_exposures for agent in members
            ),
            "mean_incumbency_opinion_shift": sum(
                agent.weight * agent.incumbency_opinion_shift for agent in members
            )
            / total,
            "mean_incumbent_familiarity": sum(
                agent.weight * agent.incumbent_familiarity for agent in members
            )
            / total,
            "incumbency_orientations": dict(
                sorted(
                    {
                        orientation: sum(
                            agent.weight
                            for agent in members
                            if agent.incumbency_orientation == orientation
                        )
                        / total
                        for orientation in {
                            agent.incumbency_orientation for agent in members
                        }
                    }.items()
                )
            ),
            "current_activities": [
                {"agent_id": agent.id, "activity": activities[agent.id]}
                for agent in members
                if agent.id in activities
            ][:5],
            "race_axis_distribution": {
                "negative_lean": negative / total,
                "undecided": max(0.0, 1.0 - negative / total - positive / total),
                "positive_lean": positive / total,
            },
            "final_vote_distribution": {
                choice: weight / total for choice, weight in sorted(votes.items())
            },
        }
    return result
