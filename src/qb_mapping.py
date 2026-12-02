import pandas as pd
import numpy as np
 
COUNTRY_CODES = {
    "d_educ_canada":      2,
    "d_educ_france":      3,
    "d_educ_germany":     4,
    "d_educ_greece":      5,
    "d_educ_hungary":     6,
    "d_educ_italy":       7,
    "d_educ_netherlands": 8,
    "d_educ_poland":      9,
    "d_educ_spain":       10,
    "d_educ_sweden":      11,
    "d_educ_uk":          12,
    "d_educ_australia":   13,
    "d_educ_india":       14,
    "d_educ_indonesia":   15,
    "d_educ_japan":       16,
    "d_educ_skorea":      17,
    "d_educ_israel":      18,
    "d_educ_turkey":      19,
    "d_educ_kenya":       20,
    "d_educ_nigeria":     21,
    "d_educ_safrica":     22,
    "d_educ_argentina":   23,
    "d_educ_brazil":      24,
    "d_educ_mexico":      25,
    
}

CODE_TO_COUNTRY = {code: name for name, code in COUNTRY_CODES.items() if code is not None}

#  note it in in range so make sure u increase the end of the range with +1 of ur actual mapping value
EDU_MAP = {
    "d_educ_canada":      {"Low": range(1, 6),  "Medium": range(6, 9),  "High": range(9, 12)},
    "d_educ_france":      {"Low": range(1, 4),  "Medium": range(4, 9),  "High": range(9, 14)},
    "d_educ_germany":     {"Low": range(1, 3),  "Medium": range(3, 5),  "High": range(5, 8)},
    "d_educ_greece":      {"Low": range(1, 5),  "Medium": range(5, 8),  "High": range(8, 13)},
    "d_educ_hungary":     {"Low": range(1, 4),  "Medium": range(4, 9),  "High": range(9, 12)},
    "d_educ_italy":       {"Low": range(1, 4),  "Medium": range(4, 6),  "High": range(6, 9)},
    "d_educ_netherlands": {"Low": range(1, 5),  "Medium": range(5, 8),  "High": range(8, 11)},
    "d_educ_poland":      {"Low": range(1, 4),  "Medium": range(4, 8),  "High": range(8, 11)},
    "d_educ_spain":       {"Low": range(1, 6),  "Medium": range(6, 8),  "High": range(8, 13)},
    "d_educ_sweden":      {"Low": range(1, 4),  "Medium": range(4, 6),  "High": range(6, 11)},
    "d_educ_uk":          {"Low": range(1, 3),  "Medium": range(3, 5),  "High": range(5, 10)},
    "d_educ_australia":   {"Low": range(1, 2),  "Medium": range(2, 3),  "High": range(3, 4)},
    "d_educ_india":       {"Low": range(1, 6),  "Medium": range(6, 9),  "High": range(9, 12)},
    "d_educ_indonesia":   {"Low": range(1, 7),  "Medium": range(7, 8),  "High": range(8, 13)},
    "d_educ_japan":       {"Low": range(1, 4),  "Medium": range(4, 5),  "High": range(5, 10)},
    "d_educ_skorea":      {"Low": range(1, 5),  "Medium": range(5, 7),  "High": range(7, 11)},
    "d_educ_israel":      {"Low": range(1, 5),  "Medium": [*range(5, 11), 12],  "High": [11, *range(13, 16)]},
    "d_educ_turkey":      {"Low": range(1, 7),  "Medium": range(7,9),  "High": range(9, 12)},
    "d_educ_kenya":       {"Low": range(1, 7),  "Medium": range(7, 10),  "High": range(10, 14)},
    "d_educ_nigeria":     {"Low": range(1, 5),  "Medium": range(5, 7),   "High": range(7, 12)},
    "d_educ_safrica":     {"Low": range(1, 7),  "Medium": range(7, 12),  "High": range(12, 21)},
    "d_educ_argentina":   {"Low": range(1, 5),  "Medium": range(5, 8),   "High": range(8, 12)},
    "d_educ_brazil":      {"Low": range(1, 7),  "Medium": range(7, 9),   "High": range(9, 13)},
    "d_educ_mexico":      {"Low": range(1, 6),  "Medium": range(6, 10),  "High": range(10, 13)},
}
 
# Flatten into {country: {code: level}} for fast lookup
LOOKUP = {
    country: {code: level for level, codes in levels.items() for code in codes}
    for country, levels in EDU_MAP.items()
} 

def classify_education(row):
    """Return Low/Medium/High for one respondent, or NaN if missing."""

    key = CODE_TO_COUNTRY.get(row["country"])
    if key is None:
        return np.nan
 
    value = row[key]
    if pd.isna(value):
        return np.nan
 
    return LOOKUP[key].get(int(value), np.nan)

def adjust_germany_vocational(row):
    """For Germany, code 3 depends on vocational training:
       vocational = 1 (Yes) -> Medium
       vocational = 2 (No)  -> Low"""
    
    if CODE_TO_COUNTRY.get(row["country"]) != "d_educ_germany" or row["d_educ_germany"] != 3:
        return row["edu_level"]
 
    vocational = row["d_educ_germany_vocational"]
    if vocational == 1:
        return "Medium"
    else:
        return "Low"


# ---------------------------------------------------------------
# Income: Lower / Higher within each country
# country code: (main income column, follow-up column, cut-off)
# cut-off = last code at or below the amount in Pew's follow-up question
# ---------------------------------------------------------------
INCOME_MAP = {
    2:  ("d_income_canada",      "d_income2_canada",      5),   # $65,000 / year
    3:  ("d_income_france",      "d_income2_france",      5),   # €2,150 / month
    4:  ("d_income_germany",     "d_income2_germany",     6),   # €2,800 / month
    5:  ("d_income_greece",      "d_income2_greece",      6),   # €1,300 / month
    6:  ("d_income_hungary",     "d_income2_hungary",     7),   # 450,000 HUF / month
    7:  ("d_income_italy",       "d_income2_italy",       5),   # €1,500 / month
    8:  ("d_income_netherlands", "d_income2_netherlands", 4),   # €2,800 falls inside band 4
    9:  ("d_income_poland",      "d_income2_poland",      5),   # 5,500 PLN / month
    10: ("d_income_spain",       "d_income2_spain",       5),   # €1,750 / month
    11: ("d_income_sweden",      "d_income2_sweden",      7),   # 35,000 kr / month
    # 12: UK handled separately below
    # 13: Australia has no income question
    14: ("d_income_india",       "d_income2_india",       5),   # Rs 8,500 / month
    15: ("d_income_indonesia",   "d_income2_indonesia",   6),   # Rp 2,500,000 / month
    16: ("d_income_japan",       "d_income2_japan",       6),   # ¥3,750,000 / year
    17: ("d_income_skorea",      "d_income2_skorea",      7),   # ₩4,000,000 / month
    18: ("d_income_israel",      "d_income2_israel",      5),   # 13,000 NIS / month
    19: ("d_income_turkey",      "d_income2_turkey",      6),   # 26,400 TRY / month
    20: ("d_income_kenya",       "d_income2_kenya",       6),   # 5,000 KSh / month
    21: ("d_income_nigeria",     "d_income2_nigeria",     7),   # ₦40,000 / month
    22: ("d_income_safrica",     "d_income2_safrica",     6),   # R2,500 / month
    23: ("d_income_argentina",   "d_income2_argentina",   6),   # $400,000 / month
    24: ("d_income_brazil",      "d_income2_brazil",      4),   # R$2,400 / month
    25: ("d_income_mexico",      "d_income2_mexico",      4),   # 5,400 pesos / month
}

# "No income" has the highest code number but means lowest income
NO_INCOME = {"d_income_argentina": 13, "d_income_brazil": 13, "d_income_safrica": 12}

# UK: people answered yearly, monthly OR weekly; cut-off is code 7 in all three
UK_CODE = 12
UK_COLS = ["d_income_uk_year", "d_income_uk_month", "d_income_uk_week"]
UK_CUT = 7


def classify_income(row):
    """Return Lower/Higher for one respondent, or NaN if missing."""
    code = row["country"]

    if code == UK_CODE:
        main = next((row[c] for c in UK_COLS if pd.notna(row[c])), np.nan)
        follow_col, cut, no_income = "d_income2_uk", UK_CUT, None
    elif code in INCOME_MAP:
        main_col, follow_col, cut = INCOME_MAP[code]
        main = row[main_col]
        no_income = NO_INCOME.get(main_col)
    else:
        return np.nan                      # e.g. Australia

    # 1. answered the main question
    if pd.notna(main) and main not in (98, 99):
        if main == no_income:
            return "Lower"
        return "Lower" if main <= cut else "Higher"

    # 2. said Don't know / Refused, so use the follow-up (1 = at or below, 2 = above)
    follow = row[follow_col]
    if follow == 1:
        return "Lower"
    if follow == 2:
        return "Higher"
    return np.nan


# for this script to work u need the cleaned file in this directory
df = pd.read_csv("pew_clean_p2_final.csv") 
 # ---------------------------------------------------------------
# Satisfaction: democracy (Q2A), or political system (Q2B, Form 2)
# if the democracy question wasn't asked. Same 1-4 scale in both.
# ---------------------------------------------------------------
df["satisfied_by_democracy"] = df["satisfied_democracy"].fillna(df["polsys_satisfied"])

df["edu_level"] = df.apply(classify_education, axis=1)
df["edu_level"] = df.apply(adjust_germany_vocational, axis=1)
df["income_level"] = df.apply(classify_income, axis=1)

df.to_csv("pew_with_edu.csv", index=False)
