"""Hand-written seeds. This file is the only manual input to generation.

CATEGORIES: broad problem areas. Each generated task is its own family
(base problem) inside a category, so categories can appear in every split
while a base problem lives in exactly one.

BUG_TYPES: named mutations rotated across categories so the finetuned model
cannot learn a single defect pattern.

Edit freely. Keep example specs short and keep the contested behaviour
explicit: the exposing test must be unambiguously valid against the spec.
"""

CATEGORIES: dict[str, dict] = {
    "distinctness": {
        "description": "Uniqueness and duplicate handling in sequences.",
        "examples": [
            "Return the second-largest distinct value in a list of ints; return None if fewer than two distinct values.",
            "Return the number of distinct elements in a list, treating 1 and 1.0 as the same value.",
            "Remove duplicates from a list while preserving first-occurrence order.",
        ],
    },
    "ordering_ties": {
        "description": "Sorting, ranking and top-k with explicit tie rules.",
        "examples": [
            "Return the k largest values in descending order; on ties, keep the earlier-indexed element first (stable).",
            "Rank scores so that equal scores share a rank and the next rank skips (1,2,2,4).",
            "Sort records by (age ascending, name descending).",
        ],
    },
    "boundaries": {
        "description": "Empty inputs, single elements, first/last index, inclusive vs exclusive bounds.",
        "examples": [
            "Return the index of the last occurrence of x in a list, or -1 if absent.",
            "Return the mean of a list of numbers; return 0.0 for an empty list.",
            "Return all integers in [lo, hi] inclusive divisible by d.",
        ],
    },
    "numeric_rules": {
        "description": "Rounding, integer division, modulo, clamping where the spec overrides Python defaults.",
        "examples": [
            "Round a float to the nearest integer with halves rounding away from zero (not banker's rounding).",
            "Return a mod m using the mathematical definition where the result has the sign of m.",
            "Clamp a value into [lo, hi]; if lo > hi raise ValueError.",
        ],
    },
    "string_parsing": {
        "description": "Parsing delimited text, whitespace, case, trailing separators.",
        "examples": [
            "Parse 'k=v;k2=v2' into a dict; ignore empty segments and surrounding whitespace around keys and values.",
            "Split a CSV-like line on commas, honouring double-quoted fields that may contain commas.",
            "Count words case-insensitively, where a word is a maximal run of letters.",
        ],
    },
    "aggregation": {
        "description": "Group-by, running totals, histograms; first/last group handling.",
        "examples": [
            "Group (key, value) pairs and return {key: sum} preserving first-seen key order.",
            "Return running totals of a list as a new list.",
            "Return the longest run length of equal adjacent elements; 0 for empty.",
        ],
    },
    "intervals": {
        "description": "Interval merging and overlap with explicit open/closed semantics.",
        "examples": [
            "Merge closed intervals [a,b]; intervals that touch at an endpoint are merged.",
            "Return True if two half-open intervals [a,b) and [c,d) overlap.",
            "Return the total covered length of a list of possibly overlapping closed intervals.",
        ],
    },
    "validation": {
        "description": "Predicates over strings and sequences with every case named in the spec.",
        "examples": [
            "Return True if a string of brackets ()[]{} is balanced.",
            "Return True if a string is a palindrome ignoring case and non-alphanumerics.",
            "Return True if a list is strictly increasing (not merely non-decreasing).",
        ],
    },
    "dates": {
        "description": "Calendar arithmetic with explicit leap-year and weekend rules, using datetime only.",
        "examples": [
            "Return True if a year is a leap year (divisible by 4, except centuries unless divisible by 400).",
            "Add n business days to a date, skipping Saturdays and Sundays.",
            "Return the number of days in a given month and year.",
        ],
    },
    "state_machines": {
        "description": "Small command interpreters and stacks with one transition per command.",
        "examples": [
            "Apply a list of 'push x' / 'pop' / 'undo' commands to a stack and return the final stack.",
            "Tokenize an expression of ints, + - * / and parentheses into a list of tokens.",
            "Simulate a counter with 'inc', 'dec', 'reset' commands; dec never goes below 0.",
        ],
    },
}

BUG_TYPES: dict[str, str] = {
    "off_by_one": "An index or bound is off by one (e.g. range stops one early, or uses < where <= is specified).",
    "missing_special_case": "A case the spec names explicitly (empty input, single element, duplicate, None) is not handled.",
    "wrong_comparison": "A comparison operator or tie direction is wrong (>= vs >, ascending vs descending on ties).",
    "python_default": "The implementation uses Python's default behaviour where the spec overrides it (banker's rounding, sign of %, sort stability, str.split on whitespace).",
    "early_return": "The function returns or stops before processing the last element or group.",
}

# Rotation: category -> preferred bug types, cycled by task index. Every bug type
# appears in several categories so no category is tied to one defect.
ROTATION: dict[str, list[str]] = {
    "distinctness": ["missing_special_case", "wrong_comparison", "early_return"],
    "ordering_ties": ["wrong_comparison", "python_default", "off_by_one"],
    "boundaries": ["off_by_one", "missing_special_case", "early_return"],
    "numeric_rules": ["python_default", "wrong_comparison", "missing_special_case"],
    "string_parsing": ["missing_special_case", "python_default", "off_by_one"],
    "aggregation": ["early_return", "off_by_one", "missing_special_case"],
    "intervals": ["wrong_comparison", "off_by_one", "early_return"],
    "validation": ["missing_special_case", "wrong_comparison", "python_default"],
    "dates": ["python_default", "off_by_one", "missing_special_case"],
    "state_machines": ["early_return", "missing_special_case", "wrong_comparison"],
}


def bug_type_for(category: str, index: int) -> str:
    rot = ROTATION[category]
    return rot[index % len(rot)]
