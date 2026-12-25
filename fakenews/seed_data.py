"""Small synthetic bootstrap dataset so the app runs out-of-the-box.

IMPORTANT: this is only a *bootstrap*. It teaches the stylistic model the difference between
neutral wire-style reporting and sensational / conspiratorial writing. For real evaluation
(the >85 % accuracy target in the project document) train on a proper benchmark such as the
ISOT "Fake and Real News" dataset using ``train_model.py``.

No real, named individuals are used anywhere in the templates.
"""
from __future__ import annotations

import random

LABEL_REAL = 1
LABEL_FAKE = 0

# ------------------------------------------------------------------ REAL (neutral) building blocks
COUNTRIES = ["Canada", "Japan", "Brazil", "Kenya", "Germany", "India", "Australia", "Mexico",
             "Norway", "Egypt", "Chile", "Poland", "Vietnam", "Nigeria", "Spain", "Turkey",
             "Pakistan", "Argentina", "Ireland", "Thailand", "Sweden", "Indonesia"]
AGENCIES = ["the health ministry", "the national statistics office", "the transport authority",
            "the environment agency", "the finance ministry", "the electoral commission",
            "the meteorological department", "the education ministry", "the energy regulator",
            "the central bank", "the housing authority", "the agriculture department"]
UNIVERSITIES = ["the University of Oxford", "Stanford University", "the University of Toronto",
                "ETH Zurich", "the University of Melbourne", "Tsinghua University",
                "the University of Cape Town", "McGill University", "the University of Tokyo"]
JOURNALS = ["Nature", "The Lancet", "Science", "PLOS ONE", "the British Medical Journal",
            "the Journal of Applied Physics", "Physical Review Letters"]
FINDINGS = ["a modest link between regular exercise and lower blood pressure",
            "that average coastal sea levels rose slightly over the past decade",
            "improved crop yields after changes to irrigation methods",
            "a small reduction in energy use in buildings with updated insulation",
            "that a new screening method detected early-stage disease more reliably",
            "a gradual recovery in local fish populations after fishing limits were introduced",
            "that students who slept longer performed somewhat better on standardised tests"]
TOPICS = ["unemployment fell to {p} percent in the last quarter",
          "inflation eased to {p} percent in the past year",
          "the road resurfacing programme will be completed by the end of the year",
          "new vaccination figures will be published next month",
          "the budget for public transport will rise by {p} percent",
          "a review of school funding will begin in the spring",
          "exports increased by {p} percent compared with the same period last year",
          "the new rail line will open to passengers in the coming months"]
COMPANIES = ["Northwind Energy", "Bluepeak Logistics", "Harbor Foods", "Metrolink Systems",
             "Aurora Textiles", "Summit Pharmaceuticals", "Greenfield Retail", "Orion Software"]
BILLS = ["water conservation bill", "transport funding bill", "education reform bill",
         "public health bill", "digital privacy bill", "housing affordability bill"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
CAPITALS = [("Paris", "France"), ("Tokyo", "Japan"), ("Ottawa", "Canada"), ("Cairo", "Egypt"),
            ("Nairobi", "Kenya"), ("Berlin", "Germany"), ("Madrid", "Spain"), ("Ankara", "Turkey"),
            ("Islamabad", "Pakistan"), ("Canberra", "Australia"), ("Lima", "Peru"),
            ("Oslo", "Norway"), ("Warsaw", "Poland"), ("Hanoi", "Vietnam"), ("Dublin", "Ireland")]
FACTS = ["Water boils at 100 degrees Celsius at sea level.",
         "The Pacific Ocean is the largest ocean on Earth.",
         "The Amazon rainforest spans several countries in South America.",
         "Mount Everest is the highest mountain above sea level.",
         "Photosynthesis allows plants to convert sunlight into chemical energy.",
         "The Nile is one of the longest rivers in the world.",
         "The human heart has four chambers.",
         "Antarctica is the coldest continent on Earth.",
         "The Great Wall of China stretches across northern China.",
         "The speed of light in a vacuum is about 300,000 kilometres per second.",
         "The International Space Station orbits the Earth roughly every 90 minutes.",
         "Sound travels faster through water than through air."]

REAL_TEMPLATES = [
    "{agency} said on {day} that {topic}, according to a statement released to reporters.",
    "Officials in {country} said {topic}, citing figures from {agency}.",
    "Researchers at {univ} published a study in {journal} reporting {finding}.",
    "The central bank of {country} left interest rates unchanged on {day}, the bank said in a statement.",
    "{company} reported quarterly revenue of {n} million dollars on {day}, up {p} percent from a year earlier.",
    "{company} said on {day} it would open a new distribution centre in {country}, creating about {n} jobs.",
    "Lawmakers in {country} voted {a} to {b} on {day} to approve the {bill}.",
    "Speaking at a news conference on {day}, a spokesperson for {agency} said the figures would be reviewed.",
    "A report released by {agency} in {country} found that {topic}.",
    "Voters in {country} will go to the polls next month, the electoral commission confirmed on {day}.",
    "Scientists at {univ} said the findings, published in {journal}, still need to be replicated by other teams.",
    "The government of {country} and {country2} signed a trade agreement on {day}, officials from both countries said.",
    "Heavy rain is forecast across parts of {country} this week, according to {agency}.",
    "{company} shares closed {p} percent higher on {day} after the firm raised its annual forecast.",
    "The court in {country} adjourned the hearing until next week, a court official said on {day}.",
]

# ------------------------------------------------------------------ FAKE (sensational) building blocks
GROUPS = ["politicians", "celebrities", "the elites", "big pharma", "the government",
          "the mainstream media", "billionaires", "Hollywood stars", "banks", "scientists"]
SCANDALS = ["secretly poisoning the water supply", "hiding the truth about alien contact",
            "faking the moon landing", "controlling the weather with secret machines",
            "microchipping citizens through vaccines", "stealing your savings in a massive cover-up",
            "planning a fake pandemic", "hiding a miracle cure from the public",
            "spying on every phone in the country", "replacing real food with poison"]
MIRACLES = ["melts belly fat overnight", "cures every disease in 3 days", "reverses aging instantly",
            "makes you rich in one week", "erases wrinkles without surgery",
            "boosts your IQ by 50 points", "kills cancer cells in hours"]
FAKE_TEMPLATES = [
    "SHOCKING: {g} caught {s} - the media doesn't want you to see this!!!",
    "You won't believe what {g} are doing: {s}. Share this before it gets deleted!",
    "BREAKING!!! Leaked documents PROVE {g} are {s}",
    "This one weird trick {m} and doctors HATE it!",
    "Wake up sheeple! {g} are {s} and nobody is talking about it",
    "{g} EXPOSED: {s}. The truth they are hiding from you!",
    "Miracle fruit {m} - big pharma is furious!!!",
    "URGENT: {g} are {s}, share now before they ban this post",
    "Secret video shows {g} {s}. Mainstream media stays silent!",
    "Insider reveals {g} have been {s} for decades, cover-up confirmed",
    "Unbelievable! Grandma discovers a secret that {m}, and the truth is unbelievable",
    "They lied to you: {g} have been {s} and the proof is finally out!!!",
    "Bombshell: what {g} are hiding will make you furious, must see before it's deleted",
]
FAKE_PLAIN = [
    "The moon landing was staged in a film studio.",
    "Vaccines contain tracking microchips that let the government follow you.",
    "The earth is flat and space agencies are hiding it from the public.",
    "Drinking bleach cures viral infections.",
    "Mobile phone towers spread deadly viruses across cities.",
    "The pandemic was planned by a secret group of billionaires.",
    "Chemtrails from aeroplanes are used to control the population.",
    "Eating one lemon a day makes cancer disappear completely.",
    "Airplanes spray mind control chemicals over major cities every night.",
    "Scientists have secretly confirmed that the sun will go dark next month.",
    "Fluoride in tap water is a plot to make people obedient.",
    "A secret cabal runs every government in the world from underground bunkers.",
    "Wi-Fi signals cause instant memory loss in children.",
    "The government is hiding a cure for all diseases to protect profits.",
]


def _fill(template: str, rng: random.Random) -> str:
    country, country2 = rng.sample(COUNTRIES, 2)
    a = rng.randint(120, 260)
    return template.format(
        agency=rng.choice(AGENCIES).capitalize() if template.startswith("{agency}") else rng.choice(AGENCIES),
        day=rng.choice(WEEKDAYS), country=country, country2=country2,
        univ=rng.choice(UNIVERSITIES), journal=rng.choice(JOURNALS), finding=rng.choice(FINDINGS),
        topic=rng.choice(TOPICS).format(p=round(rng.uniform(1.1, 9.8), 1)),
        company=rng.choice(COMPANIES), n=rng.randint(12, 950), p=round(rng.uniform(1.1, 9.8), 1),
        a=a, b=rng.randint(40, 119), bill=rng.choice(BILLS),
        g=rng.choice(GROUPS), s=rng.choice(SCANDALS), m=rng.choice(MIRACLES),
    )


def build_seed_dataset(n_per_class: int = 450, seed: int = 42) -> tuple[list[str], list[int]]:
    """Return (texts, labels) with label 1 = Real (neutral style), 0 = Fake (sensational)."""
    rng = random.Random(seed)
    real: set[str] = set()
    fake: set[str] = set()

    # hand-written short statements (also teach the model about short factual statements)
    for cap, country in CAPITALS:
        real.add(f"{cap} is the capital of {country}.")
    real.update(FACTS)
    fake.update(FAKE_PLAIN)

    attempts = 0
    while (len(real) < n_per_class or len(fake) < n_per_class) and attempts < 50_000:
        attempts += 1
        if len(real) < n_per_class:
            real.add(_fill(rng.choice(REAL_TEMPLATES), rng))
        if len(fake) < n_per_class:
            fake.add(_fill(rng.choice(FAKE_TEMPLATES), rng))

    real_l, fake_l = sorted(real), sorted(fake)
    texts = real_l + fake_l
    labels = [LABEL_REAL] * len(real_l) + [LABEL_FAKE] * len(fake_l)
    return texts, labels
